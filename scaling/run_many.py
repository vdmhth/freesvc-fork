"""Chay lan luot nhieu run trong mot session Kaggle, dung dung gio, tu tiep tuc o session sau.

    python -m scaling.run_many --runs N010 N100 F010 --prepared SHARD_DIR... --out /kaggle/working/runs \
        --previous RUN_DIR_CU... --deadline_unix T [--steps 100000]

Voi moi run: da xong trong --previous thi bo qua (khong chep lai); dang do thi tiep tuc tu ban co
nhieu buoc nhat; con lai thi bat dau tu FreeVC. Mot run loi khong chan cac run sau. Ma thoat khac 0
chi khi ca session khong train duoc gi, vi notebook loi thi Kaggle khong cho dung output.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from scaling.common import SPLITS, load_run, write_json
from scaling.run import newest_pair

RUN_GB = 5.5                     # mot run 100k buoc luc nhieu nhat: 5 snapshot + 2 cap G/D


def step_of(d):
    if (f := d / "STATUS.json").exists():
        return json.loads(f.read_text())["step"]
    pair = newest_pair(d)        # session truoc bi ngat giua chung
    return pair[0] if pair else 0


def previous(run, dirs, steps, sha):
    """(buoc, thu muc) cua ban cu tien xa nhat, chi tinh ban cung danh sach clip va so buoc."""
    best = (0, None)
    for d in map(Path, dirs):
        info = json.loads((d / "run_info.json").read_text(encoding="utf-8"))
        if info["run"] != run:
            continue
        if (info["steps"], info["clips_sha256"]) != (steps, sha):
            print(f"{run}: bo qua {d} (khac danh sach clip hoac so buoc)", flush=True)
            continue
        best = max(best, (step_of(d), d), key=lambda x: x[0])
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--prepared", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--previous", nargs="*", default=[], help="thu muc run cua cac session truoc")
    ap.add_argument("--splits", default=str(SPLITS))
    ap.add_argument("--steps", type=int, default=100_000)
    ap.add_argument("--deadline_unix", type=float, required=True)
    ap.add_argument("--min_minutes", type=float, default=20, help="con it hon thi khong mo run moi")
    ap.add_argument("--max_gb", type=float, default=19.0)
    ap.add_argument("run_args", nargs="*", help="tham so them cho scaling.run (dat sau --)")
    a = ap.parse_args()

    out, rows, trained = Path(a.out), [], 0
    shas = {r: load_run(r, a.splits)[1]["clips_sha256"] for r in a.runs}        # sai ten run thi bao ngay
    stop = ""
    for run in a.runs:
        here = (step_of(out / run), out / run) if (out / run / "run_info.json").exists() else (0, None)
        old = previous(run, a.previous, a.steps, shas[run])
        start, src = max(here, old, key=lambda x: x[0])
        if start >= a.steps:
            rows.append(dict(run=run, state="done", start=start, step=start, note=f"xong tu truoc: {src}"))
            continue
        if not stop:
            used = sum(f.stat().st_size for f in out.rglob("*") if f.is_file()) / 1e9 if out.exists() else 0
            if a.deadline_unix - time.time() < a.min_minutes * 60:
                stop = "het gio"
            elif used + RUN_GB > a.max_gb:
                stop = f"output da {used:.1f} GB"
        if stop:
            rows.append(dict(run=run, state="paused" if start else "waiting", start=start, step=start, note=stop))
            continue
        cmd = [sys.executable, "-m", "scaling.run", "--run", run, "--prepared", *a.prepared, "--out", str(out),
               "--splits", a.splits, "--steps", str(a.steps), "--deadline_unix", str(a.deadline_unix)]
        if start and src != out / run:
            cmd += ["--resume_from", str(src)]
        code = subprocess.run(cmd + a.run_args).returncode
        f = out / run / "STATUS.json"
        st = json.loads(f.read_text()) if f.exists() else dict(state="failed", step=start)
        if code:
            st["state"] = "failed"
        trained += max(0, st["step"] - start)
        rows.append(dict(run=run, state=st["state"], start=start, step=st["step"], note=f"loi, ma {code}" if code else ""))

    write_json(out / "QUEUE.json", dict(steps=a.steps, runs=rows))
    print(f"\n{'run':<9}{'trang thai':<11}{'tu buoc':>9}{'den buoc':>10}  ghi chu")
    for r in rows:
        print(f"{r['run']:<9}{r['state']:<11}{r['start']:>9}{r['step']:>10}  {r['note']}")
    failed = [r["run"] for r in rows if r["state"] == "failed"]
    if failed:
        print(f"\n!!! RUN LOI: {', '.join(failed)}. Xem log phia tren.")
    if all(r["state"] == "done" for r in rows):
        print("\nTat ca run trong danh sach da xong.")
    elif not failed:
        print("\nChua xong: luu version, gan output nay vao roi chay lai y nguyen (dong cuoi cua log bao neu con can output cu).")
    sys.exit(1 if failed and not trained else 0)


if __name__ == "__main__":
    main()
