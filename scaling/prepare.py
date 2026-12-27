"""Wav 24 kHz mono PCM16 + F0 RMVPE cho FreeSVC. Chay lai thi lam tiep.

Audio lead (moi clip, dung cho ca HT1 va HT2):
    python -m scaling.prepare --src lead_part1 lead_part2 --want name_map.csv --out freesvc_24k

GTSinger va PopBuTFy (base va dev cua HT2), theo clips.tsv dung chung voi HQ-SVC:
    python -m scaling.prepare --shard gt --root /kaggle/input --out prepared/gt
--root la thu muc bat ky phia tren audio goc; script tu tim cho khop voi relpath trong clips.tsv.

Ra: OUT/audio/english/<singer>/<clip>.wav, OUT/pitch_features/english/<singer>/<clip>_pitch.pt,
OUT/report.csv, OUT/prep_info.json. Khong cat im lang va khong bo clip nao.

CPU doc, resample va ghi trong luc GPU tinh F0 theo batch; self_check so voi ham goc cua repo tren clip that.
"""
import argparse
import csv
import hashlib
import json
import multiprocessing
import os
import re
import sys
import time
import types
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf

from scaling.common import HOP, LANG, REPO, SPLITS, SR, load_clips, wav_rel

THRESHOLD = 0.05
FORBIDDEN = re.compile("['\"*:<>?|\uff1f]")      # ky tu Kaggle cam, ban upload GTSinger doi thanh _
FIELDS = ["path", "seconds", "peak", "rms_db", "voiced", "f0_median", "f0_over_800"]


def find_clips(srcs):
    """<Singer>/<file>.wav -> duong dan. Trung ten giua hai nguon thi lay ban dau."""
    out = {}
    for s in srcs:
        for d in sorted(p for p in Path(s).iterdir() if p.is_dir() and p.name != "manifest"):
            for f in sorted(d.glob("*.wav")):
                out.setdefault(f"{d.name}/{f.name}", f)
    return out


def find_audio(top, rels, max_depth=9):
    """Duong dan that cua tung relpath. Goc = thu muc nong nhat duoi `top` chua chung (thu 3 clip rai deu).

    Kaggle cam vai ky tu trong ten file nen ban upload doi chung thanh _; clips.tsv va ten wav dau ra van theo ten goc.
    """
    def real(d, r):
        p = d / r
        return p if p.is_file() else d / FORBIDDEN.sub("_", r)
    probe, level = [rels[0], rels[len(rels) // 2], rels[-1]], [Path(top)]
    for _ in range(max_depth):
        for d in level:
            if all(real(d, r).is_file() for r in probe):
                with ThreadPoolExecutor(16) as ex:
                    paths = list(ex.map(lambda r: real(d, r), rels))
                    lost = [str(p) for p, ok in zip(paths, ex.map(Path.is_file, paths)) if not ok]
                if lost:
                    raise SystemExit(f"{len(lost)}/{len(rels)} clip khong co file, vi du {lost[:3]}")
                assert len(set(paths)) == len(rels), "hai clip tro vao cung mot file sau khi doi ten"
                print(f"audio goc o {d}, {sum(p != d / r for p, r in zip(paths, rels))} clip co ten da doi cho Kaggle", flush=True)
                return paths
        level = [Path(e.path) for d in level for e in os.scandir(d) if e.is_dir()]
    raise SystemExit(f"khong thay audio goc duoi {top}: can mot thu muc chua {probe[0]}")


def wav_ok(path, n):
    try:
        i = sf.info(str(path))
        return (i.samplerate, i.channels, i.subtype) == (SR, 1, "PCM_16") and abs(i.frames - n) <= 1
    except Exception:
        return False


def resample(job):
    """Tra ve mau int16 cua wav 24 kHz (doc lai neu da co), hoac chuoi bao loi."""
    src, dst = job
    try:
        i = sf.info(str(src))
        if wav_ok(dst, i.frames * SR / i.samplerate):
            return sf.read(str(dst), dtype="int16")[0]
        import soxr
        x, sr = sf.read(str(src), dtype="float32", always_2d=True)
        y = soxr.resample(x.mean(1), sr, SR, quality="HQ")          # giong librosa.load cua code goc
        peak = float(np.abs(y).max()) if len(y) else 0.0
        if peak > 1.0:                                              # nhu scripts/downsample.py
            y = 0.98 * y / peak
        y = np.round(y * 32767).astype(np.int16)
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(dst.name + ".tmp")
        sf.write(str(tmp), y, SR, subtype="PCM_16", format="WAV")
        os.replace(tmp, dst)
        return y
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


def mel_of(rm, x):
    """Log-mel cua mot clip, nhu RMVPE.infer_from_audio."""
    import torch
    from torchaudio.transforms import Resample
    if SR not in rm.resample_kernel:
        rm.resample_kernel[SR] = Resample(SR, 16000, lowpass_filter_width=128).to(rm.dtype).to(rm.device)
    y = torch.from_numpy(x).to(rm.device)[None].to(rm.dtype)
    return rm.mel_extractor.to(rm.device)(rm.resample_kernel[SR](y), center=True).to(rm.dtype)[0]


def to_hz(p, thred):
    """Nhu RMVPE.decode (trung binh co trong so quanh dinh, 0 neu dinh <= thred), tinh ca lo mot luot."""
    import torch
    from models.f0_predictor.rmvpe.constants import CONST, N_CLASS
    cents = 20 * torch.arange(N_CLASS, device=p.device) + CONST
    i = p.argmax(-1, keepdim=True) + torch.arange(-4, 5, device=p.device)
    j = i.clamp(0, N_CLASS - 1)
    w = p.gather(-1, j) * ((i >= 0) & (i < N_CLASS))
    c = (w * cents[j]).sum(-1) / w.sum(-1)
    c = torch.where(p.amax(-1) > thred, c, torch.zeros_like(c))
    return torch.where(c != 0, 10 * 2 ** (c / 1200), torch.zeros_like(c))


def f0_batch(model, wavs):
    """[(F0, huu thanh)] cho cac clip co cung so khung sau khi dem len boi so cua 32."""
    import torch
    import torch.nn.functional as F
    rm = model.rmvpe
    with torch.no_grad():
        mels = [mel_of(rm, x.astype(np.float32) / 32768) for x in wavs]
        T = 32 * ((mels[0].shape[-1] - 1) // 32 + 1)
        f = to_hz(rm.model(torch.stack([F.pad(m, (0, T - m.shape[-1])) for m in mels])).float(), THRESHOLD).cpu()
    out = []
    for x, m, y in zip(wavs, mels, f):
        y, n = y[:m.shape[-1]], len(x) // HOP
        out.append((np.zeros(n), np.zeros(n)) if bool((y == 0).all()) else model.post_process(y, SR, y, n))
    return out


def self_check(model, wavs):
    """So voi ham goc compute_f0_uv cua repo tren vai clip that, tren chinh may nay."""
    import torch
    worst = 0.0
    for x in wavs:
        with torch.no_grad():
            a, ua = model.compute_f0_uv(x.astype(np.float32) / 32768)
        b, ub = f0_batch(model, [x, x])[1]
        a, b, ua, ub = (np.asarray(v, np.float64) for v in (a, b, ua, ub))
        both = (a > 0) & (b > 0)
        if a.shape != b.shape or (ua != ub).mean() > 0.005:
            raise SystemExit("Cach tinh nhanh lech huu thanh so voi code goc, gui log nay lai")
        if both.any():
            worst = max(worst, float(np.percentile(1200 * np.abs(np.log2(a[both] / b[both])), 99)))
    print(f"So voi code goc tren {len(wavs)} clip: lech {worst:.4f} cent (99% so khung)", flush=True)
    if worst > 1:
        raise SystemExit("Cach tinh nhanh lech hon 1 cent so voi code goc, gui log nay lai")


def save_one(x, f0, uv, out):
    import torch
    f0, uv = np.asarray(f0, np.float32), np.asarray(uv)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    torch.save(torch.from_numpy(f0.copy()), tmp)
    os.replace(tmp, out)
    y, v = x.astype(np.float64) / 32768, f0[uv > 0]
    return dict(seconds=round(len(x) / SR, 3), peak=round(float(np.abs(y).max()), 4),
                rms_db=round(float(10 * np.log10(np.mean(y * y) + 1e-12)), 1),
                voiced=round(float((uv > 0).mean()), 3),
                f0_median=round(float(np.median(v)), 1) if len(v) else 0,
                f0_over_800=round(float((v > 800).mean()), 4) if len(v) else 0)


def run(todo, get_model, row_of, jobs, batch, window=1024):
    """todo: [(rel, src, wav, pitch)]. Tra ve danh sach loi. CPU luon chuan bi truoc mot cua so clip."""
    from collections import defaultdict
    t0, done, errors, model, wait = time.time(), 0, [], None, defaultdict(list)
    with ProcessPoolExecutor(jobs, mp_context=multiprocessing.get_context("fork")) as cpu, ThreadPoolExecutor(4) as disk:
        submit = lambda k: [(t, cpu.submit(resample, (t[1], t[2]))) for t in todo[k:k + window]]
        writes = []

        def flush(items):
            nonlocal done
            for (t, x), (f0, uv) in zip(items, f0_batch(model, [x for _, x in items])):
                writes.append((t[0], disk.submit(save_one, x, f0, uv, t[3])))
            done += len(items)

        nxt = submit(0)
        for k in range(0, len(todo), window):
            cur, nxt = nxt, submit(k + window)
            for t, fut in cur:
                x = fut.result()
                if isinstance(x, str):
                    errors.append(x)
                    continue
                if model is None:
                    model = get_model()
                    self_check(model, [y for y in (g.result() for _, g in cur[:3]) if not isinstance(y, str)])
                key = -(-len(x) * 16000 // SR) // 160 // 32         # cung so khung sau khi dem
                wait[key].append((t, x))
                if len(wait[key]) >= batch:
                    flush(wait.pop(key))
            if k + window >= len(todo):
                for key in list(wait):
                    flush(wait.pop(key))
            for rel, w in writes:
                row_of(rel, w.result())
            writes.clear()
            dt = time.time() - t0
            print(f"  {done}/{len(todo)} clip, {dt / 60:.1f} phut, con khoang {dt / max(done, 1) * (len(todo) - done) / 60:.0f} phut",
                  flush=True)
    return errors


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
    ap.add_argument("--root", help="thu muc phia tren audio goc, dung voi --shard")
    ap.add_argument("--splits", default=str(SPLITS))
    ap.add_argument("--out", required=True)
    ap.add_argument("--want", help="name_map.csv, de kiem tra du clip")
    ap.add_argument("--device", help="bo trong: dung GPU neu co")
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 4)
    a = ap.parse_args()
    if not a.device:
        import torch
        a.device = "cuda" if torch.cuda.is_available() else "cpu"
    if bool(a.src) == bool(a.shard):
        raise SystemExit("can dung mot trong hai: --src hoac --shard")
    if a.src:
        clips = find_clips(a.src)
    else:
        rows = [c for c in load_clips(a.splits).values() if c["shard"] == a.shard]
        if not rows:
            raise SystemExit(f"clips.tsv khong co clip nao cua shard {a.shard}")
        print(f"{a.shard}: {len(rows)} clip", flush=True)
        paths = find_audio(a.root, [c["relpath"] for c in rows])
        clips = {wav_rel(c).split("/", 1)[1]: p for c, p in zip(rows, paths)}
        assert len(clips) == len(rows), "hai clip trung ten file"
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
    report = out / "report.csv"
    rows = {r["path"]: r for r in csv.DictReader(open(report, encoding="utf-8"))} if report.exists() else {}
    todo = [(r, clips[r], *paths[r]) for r in clips if r not in rows or not all(p.exists() for p in paths[r])]
    if todo:
        fresh = not report.exists()
        with open(report, "a", newline="", encoding="utf-8", buffering=1) as f:
            w = csv.DictWriter(f, FIELDS)
            if fresh:
                w.writeheader()

            def row_of(rel, stats):
                rows[rel] = dict(path=rel, **stats)
                w.writerow(rows[rel])
            errors = run(todo, lambda: load_rmvpe(a.device), row_of, a.jobs, 32 if a.device == "cuda" else 2)
        if errors:
            raise SystemExit(f"{len(errors)} clip loi khi resample, vi du: {errors[:3]}")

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
