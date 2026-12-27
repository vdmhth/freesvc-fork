# Cell chung cua cac notebook offline (make_notebooks.py tu chen vao).
import glob, json, os, shutil, subprocess, sys, time
from pathlib import Path

T0 = time.time()
INPUT, WORK, REPO = Path("/kaggle/input"), Path("/kaggle/working"), Path("/tmp/freesvc")


def scan():
    """Tim cac input theo file danh dau, khong phu thuoc ten notebook hay dataset."""
    hit = dict(code=[], ckpt=[], splits=[], prepared=[], runs=[], lead=[])
    for d, sub, files in os.walk(INPUT, followlinks=True):
        f, p = set(files), Path(d)
        if "COMMIT" in f and (p / "scaling" / "run.py").exists():
            hit["code"].append(p); sub[:] = []
        elif "prep_info.json" in f:
            hit["prepared"].append(p); sub[:] = []
        elif "run_info.json" in f:
            hit["runs"].append(p); sub[:] = []
        elif any(x.startswith("report_part") and x.endswith(".csv") for x in f):
            hit["lead"].append(p); sub[:] = []
        elif {"runs.json", "clips.tsv"} <= f:
            if json.loads((p / "runs.json").read_text())["version"] == 2:      # 1 = danh sach 46 ca si cu
                hit["splits"].append(p)
            sub[:] = []
        elif "spin.ckpt" in f and "ecapa2.pt" in f:
            hit["ckpt"].append(p)
        sub[:] = [s for s in sub if s != "pysite"]
    return hit


def only(kind, what):
    assert len(found[kind]) == 1, f"{what}: can dung 1, thay {[str(x) for x in found[kind]]}"
    return found[kind][0]


def sh(cmd):
    print("$", cmd, flush=True)
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        print(line, end="", flush=True)
    assert p.wait() == 0, "lenh tren bi loi"


found = scan()
code, ckpt = only("code", "output cua 00_code"), only("ckpt", "freesvc-offline-assets")
shutil.rmtree(REPO, ignore_errors=True)
shutil.copytree(code, REPO)
if Path("/tmp/freesvc_splits").exists():                       # danh sach nhung san trong notebook
    found["splits"] = [Path("/tmp/freesvc_splits")]
if found["splits"]:
    shutil.copytree(only("splits", "danh sach clip (runs.json)"), REPO / "scaling" / "splits", dirs_exist_ok=True)
os.chdir(REPO)
print("commit", (REPO / "COMMIT").read_text().strip())
assert (REPO / "wheels").is_dir(), "output notebook lay code la ban cu (chua co wheels): chay lai ban moi roi gan lai"
sh(f"{sys.executable} -m scaling.setup_libs {REPO}/wheels")
os.environ["FREESVC_ECAPA2"] = str(ckpt / "ecapa2.pt")
sh(f"{sys.executable} -m scaling.setup_ckpt {ckpt}")
