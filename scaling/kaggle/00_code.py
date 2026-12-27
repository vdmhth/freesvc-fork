# %% [markdown]
# # FreeSVC · 00 code (BAT internet, CPU)
#
# Clone fork o mot commit co dinh vao output, tai kem cac goi Python con thieu, roi import thu. Sua code tren git -> chay lai notebook nay ->
# cap nhat input cua cac notebook sau. Khong va code trong notebook.

# %%
REPO_URL = "https://github.com/vdmhth/freesvc-fork.git"
REF = "main"                 # nhanh hoac tag; run cho paper nen dung tag

# %%
import shutil, subprocess, sys
from pathlib import Path

OUT = Path("/kaggle/working/freesvc_code")
shutil.rmtree(OUT, ignore_errors=True)
subprocess.run(["git", "clone", "--depth", "1", "--branch", REF, REPO_URL, str(OUT)], check=True)
commit = subprocess.run(["git", "-C", str(OUT), "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
(OUT / "COMMIT").write_text(commit + "\n")
shutil.rmtree(OUT / ".git")
assert (OUT / "scaling" / "run.py").exists(), f"nhanh {REF} chua co scaling/"
print(commit)

# %%
# Cac notebook train chay offline: goi cai tu day, va phai dung cung phien ban Python voi may nay
subprocess.run([sys.executable, "-m", "pip", "wheel", "-q", "--no-deps", "-r", str(OUT / "scaling/wheels.txt"),
                "-w", str(OUT / "wheels")], check=True)
print("Python", sys.version.split()[0], "|", len(list((OUT / "wheels").glob("*.whl"))), "wheel")
subprocess.run([sys.executable, "-m", "scaling.setup_libs", str(OUT / "wheels")], cwd=OUT, check=True)
