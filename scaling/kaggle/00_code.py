# %% [markdown]
# # FreeSVC · 00 code (BAT internet, CPU)
#
# Clone fork o mot commit co dinh vao output. Sua code tren git -> chay lai notebook nay ->
# cap nhat input cua 01 va 02. Khong va code trong notebook.

# %%
REPO_URL = "https://github.com/vdmhth/freesvc-fork.git"
REF = "lead66-train"         # nhanh hoac tag; run cho paper nen dung tag

# %%
import shutil, subprocess
from pathlib import Path

OUT = Path("/kaggle/working/freesvc_code")
shutil.rmtree(OUT, ignore_errors=True)
subprocess.run(["git", "clone", "--depth", "1", "--branch", REF, REPO_URL, str(OUT)], check=True)
commit = subprocess.run(["git", "-C", str(OUT), "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
(OUT / "COMMIT").write_text(commit + "\n")
shutil.rmtree(OUT / ".git")
assert (OUT / "scaling" / "run.py").exists(), f"nhanh {REF} chua co scaling/"
print(commit)
