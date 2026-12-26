"""Train mot run FreeSVC tu danh sach clip dung chung voi HQ-SVC.

    python -m scaling.run --run N010 --prepared SHARD_DIR... --out /kaggle/working/runs \
        [--resume_from RUN_DIR_CU] [--deadline_unix T] [--steps 100000]

Moi thu can de tai lap nam trong OUT/<RUN>/run_info.json. Resume bi tu choi neu cau hinh,
danh sach clip hay so buoc khac voi run cu.
"""
import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

from scaling.common import LANG, REPO, SPLITS, csv_line, load_clips, load_run, sha256, wav_rel, write_atomic, write_json

GRID = 25_000


def link_prepared(shards, data_dir):
    """Gop cac shard thanh mot cay audio/ + pitch_features/ bang symlink theo ca si."""
    if data_dir.exists():
        shutil.rmtree(data_dir)
    for d in map(Path, shards):
        info = json.loads((d / "prep_info.json").read_text(encoding="utf-8"))
        assert info["complete"], f"{d} chua xong"
        assert info["settings"]["f0_input"] == "float", f"{d}: F0 trich tu audio int16, khac thang luc convert"
        for kind in ("audio", "pitch_features"):
            for s in sorted((d / kind / LANG).iterdir()):
                dst = data_dir / kind / LANG / s.name
                assert not dst.exists(), f"ca si {s.name} nam o hai shard"
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.symlink_to(s.resolve(), target_is_directory=True)


def write_csv(path, clips, data_dir):
    lines, missing = [], []
    for c in clips:
        rel = wav_rel(c)
        wav = data_dir / "audio" / rel
        if not (wav.exists() and (data_dir / "pitch_features" / rel.replace(".wav", "_pitch.pt")).exists()):
            missing.append(c["clip_id"])
        lines.append(csv_line(c, data_dir / "audio"))
    if missing:
        raise SystemExit(f"{len(missing)}/{len(clips)} clip chua co wav hoac pitch, vi du {missing[:5]}")
    write_atomic(path, "\n".join(lines) + "\n")


def dev_clips(run, clips, splits):
    """HT1: clip cua 4 ca si valid (cung danh sach voi HQ-SVC). HT2: PopBuTFy."""
    if "dev_clips_file" in run:
        text = (Path(splits) / run["dev_clips_file"]).read_text(encoding="utf-8")
        assert sha256(text) == run["dev_clips_sha256"], f"{run['dev_clips_file']} khong khop runs.json"
        dev = [clips[i] for i in text.split()]
    else:
        dev = [c for c in clips.values() if c["group"] == "pb"]
    assert dev, "khong co clip dev nao cho valid.csv"
    return dev


def newest_pair(run_dir):
    """Buoc lon nhat co du ca G lan D."""
    steps = {k: {int(m[1]): f for f in Path(run_dir).glob(f"{k}_*.pth")
                 if (m := re.fullmatch(rf"{k}_\d+_(\d+)\.pth", f.name))} for k in "GD"}
    both = sorted(set(steps["G"]) & set(steps["D"]))
    return (both[-1], steps["G"][both[-1]], steps["D"][both[-1]]) if both else None


def commit():
    if f := next((p for p in (REPO / "COMMIT",) if p.exists()), None):
        return f.read_text().strip()
    r = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True)
    return r.stdout.strip() or None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--prepared", nargs="+", required=True, help="thu muc da chuan bi (co prep_info.json)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--splits", default=str(SPLITS))
    ap.add_argument("--steps", type=int, default=100_000)
    ap.add_argument("--config", default="config_scaling")
    ap.add_argument("--data_dir", default="/tmp/freesvc_data")
    ap.add_argument("--resume_from", default=None)
    ap.add_argument("--deadline_unix", type=float, default=None)
    ap.add_argument("--train_script", default=str(REPO / "train.py"), help="chi dung khi test")
    ap.add_argument("overrides", nargs="*", help="override hydra, vi du train.sampling=speaker (dat sau --)")
    a = ap.parse_args()

    meta, run, ids = load_run(a.run, a.splits)
    clips = load_clips(a.splits)
    run_dir, data_dir = (Path(a.out) / a.run).resolve(), Path(a.data_dir)

    # moc cung so epoch voi run tham chieu (N100) khi run do chay het a.steps
    ref = meta["runs"].get(meta.get("reference_run"), run)
    em = min(a.steps, max(1, round(a.steps * run["n_clips"] / ref["n_clips"])))
    if run.get("kind") == "compare":                       # HT1: khong co moc cung epoch
        em = a.steps
    snaps = sorted(set(range(GRID, a.steps, GRID)) | {em, a.steps})

    cfg = (REPO / "configs" / f"{a.config}.yaml").read_text(encoding="utf-8")
    spec = dict(run=a.run, seed=run["seed"], steps=a.steps, epoch_matched_step=em, snapshot_steps=snaps,
                n_clips=len(ids), n_singers=run.get("n_singers"), hours=run.get("hours"),
                clips_sha256=run["clips_sha256"], config=yaml.safe_load(cfg), overrides=a.overrides)
    info = dict(spec, fingerprint=sha256(json.dumps(spec, sort_keys=True))[:16], commit=commit())

    pair = None
    run_dir.mkdir(parents=True, exist_ok=True)
    src = Path(a.resume_from) if a.resume_from else run_dir
    if (src / "run_info.json").exists():
        old = json.loads((src / "run_info.json").read_text(encoding="utf-8"))
        if old["fingerprint"] != info["fingerprint"]:
            diff = [k for k in spec if old.get(k) != json.loads(json.dumps(spec[k]))]
            raise SystemExit(f"{src} thuoc cau hinh khac, khong resume duoc. Khac o: {diff}")
        pair = newest_pair(src)
        if src.resolve() != run_dir:
            for f in (pair or (0,))[1:]:
                shutil.copy2(f, run_dir / f.name)
            if (src / "snapshots").is_dir():
                shutil.copytree(src / "snapshots", run_dir / "snapshots", dirs_exist_ok=True)
    elif a.resume_from:
        raise SystemExit(f"khong thay run_info.json trong {src}")
    if a.resume_from and not pair:
        raise SystemExit(f"khong co cap G/D nao trong {src}")
    write_json(run_dir / "run_info.json", info)
    if pair and pair[0] >= a.steps:
        print(f"{a.run} da xong o buoc {pair[0]}")
        return

    link_prepared(a.prepared, data_dir)
    write_csv(run_dir / "train.csv", [clips[i] for i in ids], data_dir)
    dev = dev_clips(run, clips, a.splits)
    write_csv(run_dir / "valid.csv", dev, data_dir)

    cmd = [sys.executable, a.train_script, "--config-dir", str(REPO / "configs"), "--config-name", a.config,
           f"path={run_dir}", f"seed={run['seed']}", f"data.training_files={run_dir}/train.csv",
           f"data.validation_files={run_dir}/valid.csv", f"data.pitch_features_dir={data_dir}/pitch_features",
           f"train.max_steps={a.steps}", f"train.snapshot_steps={json.dumps(snaps, separators=(',', ':'))}",
           f"train.resume_training={'true' if pair else 'false'}",
           f"train.deadline_unix={a.deadline_unix or 'null'}", *a.overrides]
    print(f"{a.run}: {len(ids)} clip, {a.steps} buoc, cung epoch o buoc {em}, "
          f"{'resume tu buoc ' + str(pair[0]) if pair else 'bat dau tu FreeVC'}", flush=True)
    code = subprocess.run(cmd, cwd=REPO).returncode
    last = newest_pair(run_dir)
    step = last[0] if last else 0
    state = "failed" if code else "done" if step >= a.steps else "paused"
    write_json(run_dir / "STATUS.json", dict(state=state, step=step, exit_code=code))
    print(f"{a.run}: {state} o buoc {step}")
    sys.exit(code)


if __name__ == "__main__":
    main()
