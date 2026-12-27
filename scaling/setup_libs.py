"""Cai cac goi con thieu tu thu muc wheel (khong can internet), roi import thu toan bo code train.

    python -m scaling.setup_libs WHEEL_DIR

Goi image da co thi giu nguyen, nen khong dung toi torch, numpy, transformers cua Kaggle.
"""
import re
import subprocess
import sys
from importlib import metadata
from pathlib import Path

from scaling.common import REPO

MODULES = ["train", "scaling.run_many", "scaling.check_encoders", "scaling.infer", "scaling.prepare"]


def norm(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def main(folder):
    wheels = {norm(w.name.split("-")[0]): w for w in sorted(Path(folder).glob("*.whl"))}
    want = {norm(l.split("==")[0]) for l in (REPO / "scaling/wheels.txt").read_text().splitlines() if l and l[0] != "#"}
    if want - set(wheels):
        raise SystemExit(f"thieu wheel {sorted(want - set(wheels))} trong {folder}: chay lai notebook lay code (bat internet)")
    have = {norm(d.metadata["Name"]) for d in metadata.distributions() if d.metadata["Name"]}
    todo = [str(w) for n, w in wheels.items() if n not in have]
    if todo:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", *todo], check=True)
    print("da cai:", ", ".join(Path(w).name.split("-")[0] for w in todo) or "khong thieu goi nao", flush=True)
    code = f"import importlib, torch\nfor m in {MODULES}: importlib.import_module(m)\nprint('import OK, torch', torch.__version__)"
    if subprocess.run([sys.executable, "-W", "ignore", "-c", code], cwd=REPO).returncode:
        raise SystemExit("import loi, xem dong tren")


if __name__ == "__main__":
    main(sys.argv[1])
