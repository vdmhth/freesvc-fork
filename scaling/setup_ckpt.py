"""Dat checkpoint vao dung cho cho may offline: python -m scaling.setup_ckpt CKPT_DIR"""
import hashlib
import sys
from pathlib import Path

from scaling.common import REPO

HUBERT_URL = "https://huggingface.co/s3prl/converted_ckpts/resolve/main/hubert_base_ls960.pt"


def main(ckpt_dir):
    src = Path(ckpt_dir).resolve()
    s3prl = Path.home() / ".cache/s3prl/download"        # s3prl tim file theo sha256 cua URL
    where = {
        "freevc-24.pth": REPO / "pretrained/freevc-24.pth",
        "D-freevc-24.pth": REPO / "pretrained/D-freevc-24.pth",
        "spin.ckpt": REPO / "models/spin/spin.ckpt",
        "rmvpe.pt": REPO / "models/f0_predictor/ckpt/rmvpe.pt",
        "hubert_base_ls960.pt": s3prl / f"{hashlib.sha256(HUBERT_URL.encode()).hexdigest()}.hubert_base_ls960.pt",
    }
    missing = [n for n in (*where, "ecapa2.pt") if not (src / n).is_file()]
    if missing:
        raise SystemExit(f"thieu trong {src}: {missing}")
    for name, dst in where.items():
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.is_symlink() or dst.exists():
            dst.unlink()
        dst.symlink_to(src / name)
        print("ok", dst)
    print(f"export FREESVC_ECAPA2={src / 'ecapa2.pt'}")


if __name__ == "__main__":
    main(sys.argv[1])
