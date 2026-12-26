"""Wav 24 kHz mono PCM16 + F0 RMVPE cho FreeSVC. Chay lai thi lam tiep.

Audio lead (moi clip, dung cho ca HT1 va HT2):
    python -m scaling.prepare --src lead_part1 lead_part2 --want name_map.csv --out freesvc_24k

GTSinger va PopBuTFy (base va dev cua HT2), theo clips.tsv dung chung voi HQ-SVC:
    python -m scaling.prepare --shard gt --root gt=/duong/dan --out prepared/gt

Ra: OUT/audio/english/<singer>/<clip>.wav, OUT/pitch_features/english/<singer>/<clip>_pitch.pt,
OUT/report.csv, OUT/prep_info.json. Khong cat im lang va khong bo clip nao.
"""
import argparse
import csv
import hashlib
import json
import os
import sys
import time
import types
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf

from scaling.common import HOP, LANG, REPO, SPLITS, SR, load_clips, wav_rel

THRESHOLD = 0.05
FIELDS = ["path", "seconds", "peak", "rms_db", "voiced", "f0_median", "f0_over_800"]


def find_clips(srcs):
    """<Singer>/<file>.wav -> duong dan. Trung ten giua hai nguon thi lay ban dau."""
    out = {}
    for s in srcs:
        for d in sorted(p for p in Path(s).iterdir() if p.is_dir() and p.name != "manifest"):
            for f in sorted(d.glob("*.wav")):
                out.setdefault(f"{d.name}/{f.name}", f)
    return out


def wav_ok(path, n):
    try:
        i = sf.info(str(path))
        return (i.samplerate, i.channels, i.subtype) == (SR, 1, "PCM_16") and abs(i.frames - n) <= 1
    except Exception:
        return False


def resample(job):
    src, dst = job
    try:
        i = sf.info(str(src))
        if wav_ok(dst, i.frames * SR / i.samplerate):
            return None
        import soxr
        x, sr = sf.read(str(src), dtype="float32", always_2d=True)
        y = soxr.resample(x.mean(1), sr, SR, quality="HQ")          # nhu librosa.load luc convert
        peak = float(np.abs(y).max()) if len(y) else 0.0
        if peak > 1.0:                                              # nhu scripts/downsample.py
            y = 0.98 * y / peak
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(dst.name + ".tmp")
        sf.write(str(tmp), np.round(y * 32767).astype(np.int16), SR, subtype="PCM_16", format="WAV")
        os.replace(tmp, dst)
        return None
    except Exception as e:
        return f"{src}: {type(e).__name__}: {e}"


def load_rmvpe(device):
    """Lop RMVPE cua repo, khong import ca package models (keo theo s3prl)."""
    if "models" not in sys.modules:
        pkg = types.ModuleType("models")
        pkg.__path__ = [str(REPO / "models")]
        sys.modules["models"] = pkg
    from models.f0_predictor import get_f0_predictor
    return get_f0_predictor("rmvpe", sampling_rate=SR, hop_length=HOP, device=device, threshold=THRESHOLD)


def f0_stage(todo, model, on_done):
    import torch
    t0, ahead = time.time(), 32
    read = lambda p: sf.read(str(p), dtype="int16")[0]
    with ThreadPoolExecutor(4) as pool:
        futs = [pool.submit(read, w) for _, w, _ in todo[:ahead]]
        for k, (rel, _, out) in enumerate(todo):
            x, futs[k] = futs[k].result(), None
            if k + ahead < len(todo):
                futs.append(pool.submit(read, todo[k + ahead][1]))
            with torch.no_grad():
                f0, uv = model.compute_f0_uv(x)                     # int16 duoc chia ve [-1, 1] trong lop RMVPE
            f0, uv = np.asarray(f0, np.float32), np.asarray(uv)
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp = out.with_name(out.name + ".tmp")
            torch.save(torch.from_numpy(f0.copy()), tmp)
            os.replace(tmp, out)
            y, v = x.astype(np.float64) / 32768, f0[uv > 0]
            on_done(dict(path=rel, seconds=round(len(x) / SR, 3), peak=round(float(np.abs(y).max()), 4),
                         rms_db=round(float(10 * np.log10(np.mean(y * y) + 1e-12)), 1),
                         voiced=round(float((uv > 0).mean()), 3),
                         f0_median=round(float(np.median(v)), 1) if len(v) else 0,
                         f0_over_800=round(float((v > 800).mean()), 4) if len(v) else 0))
            if k % 1000 == 999 or k + 1 == len(todo):
                left = (time.time() - t0) / (k + 1) * (len(todo) - k - 1) / 60
                print(f"  F0 {k + 1}/{len(todo)}, con khoang {left:.0f} phut", flush=True)


def verify(wav, pitch):
    import torch
    try:
        i = sf.info(str(wav))
        if (i.samplerate, i.channels, i.subtype) != (SR, 1, "PCM_16"):
            return "sai dinh dang wav"
        p = torch.load(str(pitch), weights_only=True)
        if p.ndim != 1 or len(p) != i.frames // HOP:
            return f"F0 dai {tuple(p.shape)}, can {i.frames // HOP}"
        return "" if bool(torch.isfinite(p).all()) else "F0 co NaN"
    except Exception as e:
        return f"{type(e).__name__}: {e}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", nargs="+", help="thu muc chua <Singer>/*.wav")
    ap.add_argument("--shard", help="shard cua clips.tsv (gt, pb)")
    ap.add_argument("--root", action="append", default=[], help="key=/duong/dan, dung voi --shard")
    ap.add_argument("--splits", default=str(SPLITS))
    ap.add_argument("--out", required=True)
    ap.add_argument("--want", help="name_map.csv, de kiem tra du clip")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 4)
    a = ap.parse_args()
    if bool(a.src) == bool(a.shard):
        raise SystemExit("can dung mot trong hai: --src hoac --shard")
    if a.src:
        clips = find_clips(a.src)
    else:
        roots = dict(r.split("=", 1) for r in a.root)
        clips = {wav_rel(c).split("/", 1)[1]: Path(roots[c["root"]]) / c["relpath"]
                 for c in load_clips(a.splits).values() if c["shard"] == a.shard}
    if not clips:
        raise SystemExit("khong co clip nao")
    if a.want:
        want = {r["new_path"] for r in csv.DictReader(open(a.want, encoding="utf-8"))}
        miss, extra = sorted(want - set(clips)), sorted(set(clips) - want)
        if miss or extra:
            raise SystemExit(f"danh sach clip khong khop: thieu {len(miss)} {miss[:5]}, la {len(extra)} {extra[:5]}")

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ckpt = REPO / "models/f0_predictor/ckpt/rmvpe.pt"
    settings = dict(sr=SR, hop=HOP, resampler="soxr HQ", f0="rmvpe", threshold=THRESHOLD, f0_input="float",
                    rmvpe_sha256=hashlib.sha256(ckpt.read_bytes()).hexdigest())
    info = out / "prep_info.json"
    if info.exists() and json.loads(info.read_text())["settings"] != settings:
        raise SystemExit(f"{out} duoc lam voi cai dat khac; doi --out")
    info.write_text(json.dumps(dict(settings=settings, complete=False), indent=1))

    paths = {r: (out / "audio" / LANG / r, out / "pitch_features" / LANG / r.replace(".wav", "_pitch.pt")) for r in clips}
    with ProcessPoolExecutor(a.jobs) as ex:
        errors = [e for e in ex.map(resample, [(clips[r], paths[r][0]) for r in clips], chunksize=32) if e]
    print(f"24 kHz: {len(clips) - len(errors)}/{len(clips)} clip", flush=True)
    if errors:
        raise SystemExit(f"{len(errors)} clip loi khi resample, vi du: {errors[:3]}")

    report = out / "report.csv"
    rows = {r["path"]: r for r in csv.DictReader(open(report, encoding="utf-8"))} if report.exists() else {}
    todo = [(r, *paths[r]) for r in clips if r not in rows or not paths[r][1].exists()]
    if todo:
        fresh = not report.exists()
        with open(report, "a", newline="", encoding="utf-8", buffering=1) as f:
            w = csv.DictWriter(f, FIELDS)
            if fresh:
                w.writeheader()

            def on_done(row):
                rows[row["path"]] = row
                w.writerow(row)
            f0_stage(todo, load_rmvpe(a.device), on_done)

    with ThreadPoolExecutor(8) as ex:
        bad = [(r, e) for r, e in zip(clips, ex.map(lambda r: verify(*paths[r]), clips)) if e]
    if bad:
        raise SystemExit(f"{len(bad)} clip khong dat kiem tra, vi du: {bad[:3]}")
    with open(report, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(rows[r] for r in clips)
    hours = sum(float(rows[r]["seconds"]) for r in clips) / 3600
    info.write_text(json.dumps(dict(settings=settings, complete=True, clips=len(clips), hours=round(hours, 2),
                                    singers=len({r.split("/")[0] for r in clips})), indent=1))
    print(f"xong: {len(clips)} clip, {hours:.2f} gio")


if __name__ == "__main__":
    main()
