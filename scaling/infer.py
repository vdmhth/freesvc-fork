"""Convert cac cap danh gia bang moi checkpoint cua cac run HT2, theo giao thuc va dinh dang cua HQ-SVC.

    python -m scaling.infer --eval_dir .../eval_pairs --corpus popbutfy --pack .../inference_pack \
        --pb_root .../popbutfy/data --runs RUN_DIR... --out OUT/popbutfy/infer

Doc output 05 cua fork HQ-SVC (pairs_, refs_, meta.json), ghi rows/<ckpt>.jsonl + wavs/ + infer_meta.json
de scaling.eval_metrics ben do cham duoc luon, va runs.json (buoc cua FreeSVC) cho eval_stats.

Convert nhu scripts/inference_online_spk.py: F0 RMVPE cat o 800 Hz, giong dich la trung binh embedding
ECAPA2 cua cac clip tham chieu (tinh bang chinh checkpoint do). Khac: F0 nhan 2^(key/12) theo cap thay cho
--pitch-factor, va noise co dinh theo cap nen cac checkpoint chi khac nhau o trong so.
"""
import argparse
import hashlib
import json
import os
import re
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

import cpu_compat
from scaling.common import HOP, LANG, REPO, SPLITS, SR, milestones, read_tsv, sha256, write_atomic, write_json

SALT = "hqsvc-scaling/v1"        # nhu HQ-SVC: cung mot cap thi cung mot seed
F0_CLIP = 800.0
SETTINGS = dict(model="FreeSVC", sr=SR, f0="rmvpe", f0_clip_hz=F0_CLIP, speaker="mean ECAPA2 embedding",
                seed="int(sha256(SALT|infer|pair_id)[:8], 16)", salt=SALT)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(1 << 20):
            h.update(b)
    return h.hexdigest()


def checkpoints(run_dirs, which):
    """{tag: duong dan snapshot}. which: 'paper' (moc cung epoch + cuoi) hoac 'all'."""
    out, newest = {}, {}
    for d in map(Path, run_dirs):
        info = json.loads((d / "run_info.json").read_text(encoding="utf-8"))
        old = newest.setdefault(info["run"], info)
        assert old["fingerprint"] == info["fingerprint"], f"{info['run']}: hai output thuoc hai cau hinh khac nhau"
        keep = {info["epoch_matched_step"], info["steps"]} if which == "paper" else set(info["snapshot_steps"])
        for f in sorted((d / "snapshots").glob("G_*.pth")):
            if (m := re.fullmatch(r"G_(\d+)\.pth", f.name)) and int(m[1]) in keep:
                out[f"{info['run']}_step{int(m[1]):07d}"] = f
    for run, info in newest.items():
        if f"{run}_step{info['steps']:07d}" not in out:
            print(f"{run}: chua train xong, chua co checkpoint cuoi", flush=True)
    return dict(sorted(out.items())), {i["steps"] for i in newest.values()}


def stats_runs(splits, steps):
    """runs.json cho eval_stats: cac run HT2 voi so buoc va moc cua FreeSVC."""
    meta = json.loads((Path(splits) / "runs.json").read_text(encoding="utf-8"))
    runs = {}
    for name, r in meta["runs"].items():
        if r["kind"] in ("nested", "clip_fraction"):
            em, snaps = milestones(meta, r, steps)
            runs[name] = {k: r[k] for k in ("name", "kind", "point", "seed", "seed_index", "n_singers", "n_singers_ms",
                                            "n_clips", "hours", "hours_ms")}
            runs[name].update(steps=steps, epoch_matched_step=em, snapshot_steps=snaps)
    return dict(version=2, model="FreeSVC", steps=steps, reference_run=meta["reference_run"], runs=runs)


def load_rows(d):
    rows = {}
    for f in sorted((Path(d) / "rows").glob("*.jsonl")):
        for line in f.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:                   # dong cuoi bi cat khi session dung dot ngot
                continue
            if (Path(d) / r["wav"]).exists():
                rows[r["checkpoint"], r["ref_mode"], r["pair_id"]] = r
    return rows


def load_audio(path):
    import librosa
    return librosa.load(str(path), sr=SR, mono=True)[0].astype(np.float32)


def build_model(device, *overrides):
    from hydra import compose, initialize_config_dir
    from models import SynthesizerTrn
    with initialize_config_dir(config_dir=str(REPO / "configs"), version_base=None):
        cfg = compose("config_scaling", overrides=["path=/tmp/freesvc_infer", f"model.device={device}", *overrides])
    net = SynthesizerTrn(cfg.data.filter_length // 2 + 1, cfg.train.segment_size // cfg.data.hop_length,
                         config=cfg, **cfg.model).to(device).eval()
    return net, torch.tensor([cfg.data.lang2id[LANG]], device=device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval_dir", required=True, help="output 05 cua HQ-SVC")
    ap.add_argument("--corpus", required=True, choices=["popbutfy", "nus48e"])
    ap.add_argument("--pack", help="inference_pack (popbutfy)")
    ap.add_argument("--pb_root", help="audio PopBuTFy (popbutfy)")
    ap.add_argument("--runs", nargs="+", required=True, help="thu muc run co snapshots/")
    ap.add_argument("--which", default="paper", choices=["paper", "all"])
    ap.add_argument("--ref_modes", default="ref20")
    ap.add_argument("--pair_splits", default="report")
    ap.add_argument("--splits", default=str(SPLITS))
    ap.add_argument("--skip_from", nargs="*", default=[], help="output infer cu: cap da convert thi khong lam lai")
    ap.add_argument("--out", required=True)
    ap.add_argument("--deadline_unix", type=float)
    ap.add_argument("--max_gb", type=float, default=18.0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    out, ev, modes = Path(a.out), Path(a.eval_dir), a.ref_modes.split(",")
    pairs = [p for p in read_tsv(ev / f"pairs_{a.corpus}.tsv") if p["split"] in a.pair_splits.split(",")]
    targets = sorted({p["tgt_singer"] for p in pairs})
    refs = {(m, t): [] for m in modes for t in targets}
    for r in sorted(read_tsv(ev / f"refs_{a.corpus}.tsv"), key=lambda r: int(r["rank"])):
        if (r["ref_mode"], r["target_singer"]) in refs:
            refs[r["ref_mode"], r["target_singer"]].append(r["path"])
    for (m, t), v in refs.items():
        assert len(v) == (20 if m == "ref20" else 1), f"{m} {t}: {len(v)} clip tham chieu"
    roots = dict(pack=a.pack, pb=a.pb_root, ev=ev)

    def resolve(key):
        kind, rel = key.split(":", 1)
        assert roots[kind], f"{key}: thieu --{'pb_root' if kind == 'pb' else 'pack'}"
        return Path(roots[kind]) / rel

    ckpts, steps = checkpoints(a.runs, a.which)
    if not ckpts:
        raise SystemExit("khong co checkpoint nao de convert")
    assert len(steps) == 1, f"cac run co so buoc khac nhau: {steps}"

    meta = dict(corpus=a.corpus, settings=SETTINGS, eval_meta=json.loads((ev / "meta.json").read_text(encoding="utf-8")),
                pairs_sha256=sha256_file(ev / f"pairs_{a.corpus}.tsv"), refs_sha256=sha256_file(ev / f"refs_{a.corpus}.tsv"))
    done = load_rows(out) if out.exists() else {}
    for d in [out, *map(Path, a.skip_from)]:
        if (d / "infer_meta.json").exists():
            old = json.loads((d / "infer_meta.json").read_text(encoding="utf-8"))
            if old["corpus"] != a.corpus:
                continue
            for k in ("settings", "pairs_sha256", "refs_sha256"):
                assert old[k] == meta[k], f"{d} duoc convert voi {k} khac"
            done.update(load_rows(d))
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "infer_meta.json", meta)
    write_json(out / "runs.json", stats_runs(a.splits, steps.pop()))
    print(f"{a.corpus}: {len(pairs)} cap x {modes} x {len(ckpts)} checkpoint, da co {len(done)} file", flush=True)

    cpu_compat.activate_cpu_fallback()
    from models.f0_predictor import get_f0_predictor
    net, lang = build_model(a.device)
    rmvpe = get_f0_predictor("rmvpe", sampling_rate=SR, hop_length=HOP, device=a.device, threshold=0.05)
    src = {}                                               # audio + F0 nguon: khong phu thuoc checkpoint
    for key in sorted({p["src_path"] for p in pairs}):
        y = load_audio(resolve(key))
        with torch.no_grad():
            f0 = np.asarray(rmvpe.compute_f0(y), np.float32)
        src[key] = (y, np.clip(f0, 0, F0_CLIP), float((f0 > F0_CLIP).mean()))
    ref_wav = {k: load_audio(resolve(k)) for v in refs.values() for k in v}
    print(f"{len(src)} clip nguon, {len(ref_wav)} clip tham chieu", flush=True)

    used = sum(f.stat().st_size for f in out.rglob("*") if f.is_file())
    state, n, t0 = "done", 0, time.time()
    for tag, path in ckpts.items():
        ck_sha = sha256_file(path)
        same = lambda m, p: done.get((tag, m, p["pair_id"]), {}).get("checkpoint_sha256") == ck_sha
        todo = [(m, p) for m in modes for p in pairs if not same(m, p)]
        if not todo:
            print(f"{tag}: da convert het", flush=True)
            continue
        net.load_state_dict(torch.load(path, map_location="cpu", weights_only=False)["model"], strict=True)
        net.eval()
        with torch.no_grad():
            wav = lambda y: torch.from_numpy(y)[None].to(a.device)
            emb = {k: net.get_spk_emb(y=wav(y)) for k, y in ref_wav.items()}
            tgt = {k: torch.stack([emb[c] for c in v]).mean(0) for k, v in refs.items()}
            for m, p in todo:
                if a.deadline_unix and time.time() > a.deadline_unix:
                    state = "paused"
                elif used > a.max_gb * 1e9:
                    state = "full"
                if state != "done":
                    break
                y, f0, over = src[p["src_path"]]
                key, seed = int(p[f"key_{m}"]), int(sha256(f"{SALT}|infer|{p['pair_id']}")[:8], 16)
                pitch = torch.from_numpy(f0 * np.float32(2 ** (key / 12)))[None, None].to(a.device)
                pitch = torch.nn.functional.interpolate(pitch, size=round(len(y) / HOP), mode="nearest")
                torch.manual_seed(seed)
                x = net.voice_conversion(y_src=wav(y), g_tgt=tgt[m, p["tgt_singer"]], pitch_tgt=pitch,
                                         lang_id_src=lang)[0, 0].float().cpu().numpy()
                assert np.isfinite(x).all(), f"{tag} {m} {p['pair_id']}: output co NaN"
                rel = Path("wavs", tag, m, p["split"], p["pair_id"].rsplit("/", 1)[1] + ".flac")
                dst = out / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                tmp = dst.with_name(dst.stem + ".tmp.flac")
                sf.write(tmp, np.clip(x, -1, 1), SR, subtype="PCM_16", format="FLAC")
                os.replace(tmp, dst)
                row = dict(checkpoint=tag, ref_mode=m, pair_id=p["pair_id"], split=p["split"], src_input=p["src_path"],
                           src_audio=p["src_path"], wav=rel.as_posix(), sha256=sha256_file(dst), samples=len(x), sr=SR,
                           src_frames=len(f0), key=key, seed=seed, peak=round(float(np.abs(x).max()), 4),
                           clipped=float((np.abs(x) > 1).mean()), f0_over_clip=round(over, 4), checkpoint_sha256=ck_sha)
                rows = out / "rows" / f"{tag}.jsonl"
                rows.parent.mkdir(exist_ok=True)
                with open(rows, "a", encoding="utf-8") as f:
                    f.write(json.dumps(row) + "\n")
                used, n = used + dst.stat().st_size, n + 1
        print(f"{tag}: {n} file trong session nay, {(time.time() - t0) / max(n, 1):.2f} s/file, {used / 1e9:.1f} GB", flush=True)
        if state != "done":
            break
    # moi (checkpoint, mode, cap) chi giu dong moi nhat
    final = {}
    for r in load_rows(out).values():
        final.setdefault(r["checkpoint"], []).append(json.dumps(r))
    for tag, lines in final.items():
        write_atomic(out / "rows" / f"{tag}.jsonl", "\n".join(lines) + "\n")
    write_json(out / "STATUS.json", dict(state=state, converted_this_session=n, unix=time.time()))
    print(f"{a.corpus}: {state}, convert {n} file")


if __name__ == "__main__":
    main()
