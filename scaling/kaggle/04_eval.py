# %% [markdown]
# # FreeSVC · 04 cham diem (offline, GPU)
#
# Dung nguyen code cham cua fork HQ-SVC (`eval_metrics`, `eval_stats`, `plot_stats`) nen hai model chung mot
# giao thuc. **Input:** output 00_assets cua HQ-SVC, moi output 03_infer cua FreeSVC, output 05_eval_pairs va
# 05_eval_pairs_nus; PopBuTFy can them output co `inference_pack/` va dataset PopBuTFy goc.
#
# Khong gan output eval cua dot 46 ca si: ten run giong nhau nhung data train khac. Lan sau gan them output cua
# chinh notebook nay thi khong phai tinh lai embedding va F0.
#
# **Output:** `freesvc_scores/<tap>/per_pair.tsv`, `stats/` (points, slopes, paired, trajectory) va `stats/figures/`.

# %%
import glob, json, os, shutil, subprocess, sys
from pathlib import Path

INPUT, WORK, REPO = Path("/kaggle/input"), Path("/kaggle/working"), Path("/tmp/HQ-SVC")


def find(p):
    return [Path(x) for x in sorted(glob.glob(f"{INPUT}/**/{p}", recursive=True))]


def sh(cmd):
    print("$", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)


assets = [p.parent for p in find("assets/manifest.json") if (p.parent / "HQ-SVC").is_dir()]
assert len(assets) == 1, f"can dung mot output 00_assets cua HQ-SVC, thay {assets}"
ASSETS = assets[0]
assert (ASSETS / "torch_hub").is_dir(), "00_assets nay chua co torch_hub, chay lai 00_assets cua HQ-SVC"
shutil.rmtree(REPO, ignore_errors=True)
shutil.copytree(ASSETS / "HQ-SVC", REPO, symlinks=True)
os.chdir(REPO)
sh(f"{sys.executable} -m pip install --no-index --no-deps --find-links {ASSETS}/wheels pyworld -q")

# %%
infer = find("freesvc_eval/*/infer/infer_meta.json")
assert infer, "chua gan output 03_infer cua FreeSVC"
per_pair, runs_json = [], set()
for corpus, folder in (("popbutfy", "eval_pairs"), ("nus48e", "eval_pairs_nus48e")):
    dirs = [p.parent for p in infer if p.parent.parent.name == corpus]
    if not dirs:
        print(f"{corpus}: chua convert, bo qua")
        continue
    ev = find(f"{folder}/pairs_{corpus}.tsv")
    assert ev, f"{corpus}: chua gan {folder}"
    runs_json |= {(d / "runs.json").read_text() for d in dirs}
    out = WORK / "freesvc_scores" / corpus
    cmd = (f"{sys.executable} -m scaling.eval_metrics --corpus {corpus} --eval_dir {ev[0].parent} "
           f"--infer_dir {' '.join(map(str, dirs))} --torch_hub {ASSETS}/torch_hub --out {out} "
           f"--ref_modes {'ref20,ref1' if corpus == 'popbutfy' else 'ref20'}")
    if corpus == "popbutfy":
        pack, pb = find("inference_pack/pairs.csv"), find("popbutfy/data")
        assert pack and pb, "PopBuTFy can inference_pack va popbutfy/data"
        cmd += f" --pack {pack[0].parent} --pb_root {pb[0]}"
    old = [p.parent for p in find(f"freesvc_scores/{corpus}/per_pair.tsv")]
    if old:
        cmd += f" --resume_from {old[-1]}"
    sh(cmd)
    per_pair.append(str(out / "per_pair.tsv"))

# %%
assert len(runs_json) == 1, "cac output 03_infer dung danh sach run hoac so buoc khac nhau"
(WORK / "freesvc_scores" / "runs.json").write_text(runs_json.pop())
RUNS = WORK / "freesvc_scores" / "runs.json"
sh(f"{sys.executable} -m scaling.eval_stats --per_pair {' '.join(per_pair)} --runs_json {RUNS} --out {WORK}/stats")
try:
    sh(f"{sys.executable} -m scaling.plot_stats --stats {WORK}/stats --runs_json {RUNS}")
except subprocess.CalledProcessError:
    print("Ve hinh bi loi (thuong do chua du run). Bang so trong stats/ van dung duoc.")
sh(f"ls -la {WORK}/stats {WORK}/stats/figures || true")
