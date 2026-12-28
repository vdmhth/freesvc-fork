# %% [markdown]
# # FreeSVC · 03 convert (offline, GPU)
#
# Convert cac cap PopBuTFy va NUS-48E bang checkpoint cua cac run HT2. **Input:** output 00_code,
# `freesvc-offline-assets`, danh sach clip (output 01_splits66), moi output 02_train da co, va:
#
# - PopBuTFy: output 05_eval_pairs cua HQ-SVC, output co `inference_pack/`, dataset PopBuTFy goc.
# - NUS-48E: output 05_eval_pairs_nus cua HQ-SVC.
#
# Tap nao gan du input thi lam tap do. Hai output 05 cua dot 46 ca si van dung duoc.
#
# Chay tung dot, tren nhieu tai khoan deu duoc: run nao co checkpoint thi convert run do. Moi run chi convert
# o MOT noi, vi luc cham se dung lai neu mot cap co hai ban khac nhau. Lam tiep dot dang do hoac co them run
# thi gan output cua chinh notebook nay vao: cap da convert khong lam lai. Luc cham gan output cua moi dot.

# %%
WHICH = "paper"              # paper: moc cung epoch + checkpoint cuoi | all: moi snapshot
EXTRA_STEPS = [75_000]       # them cac moc nay cho moi run (Vu chot 28/12/2026) | []: khong them
REF_MODES = {"popbutfy": "ref20,ref1", "nus48e": "ref20"}

# %%
# <<nb_common>>

# %%
import torch
assert torch.cuda.is_available(), "chua bat GPU"
only("splits", "output 01_splits66 cua HQ-SVC")
runs = [d for d in found["runs"] if d.parent.name == "runs" and (d / "snapshots").is_dir()
        and json.loads((d / "run_info.json").read_text())["run"][0] in "NF"]
assert runs, "chua gan output 02_train cua run HT2 nao"
print("run:", *runs, sep="\n  ")
have = {}                                        # run -> {buoc can cham: da co snapshot chua}
PICK = Path("/tmp/freesvc_pick")                 # moi run chi gom cac snapshot can cham (link, khong chep)
shutil.rmtree(PICK, ignore_errors=True)
picked = []
for n, d in enumerate(runs):
    i = json.loads((d / "run_info.json").read_text())
    bad = set(EXTRA_STEPS) - set(i["snapshot_steps"])
    assert not bad, f"{i['run']}: khong luu snapshot o buoc {sorted(bad)}, chi co {i['snapshot_steps']}"
    want = set(i["snapshot_steps"]) if WHICH == "all" else {i["epoch_matched_step"], i["steps"], *EXTRA_STEPS}
    p = PICK / str(n) / i["run"]
    (p / "snapshots").mkdir(parents=True)
    shutil.copy2(d / "run_info.json", p / "run_info.json")
    for s in sorted(want):
        f = d / "snapshots" / f"G_{s:07d}.pth"
        have.setdefault(i["run"], {})[s] = f.exists() or have.get(i["run"], {}).get(s, False)
        if f.exists():
            (p / "snapshots" / f.name).symlink_to(f)
    picked.append(p)
for r, v in sorted(have.items()):
    print(f"  {r}:", ", ".join(f"buoc {s} {'co' if ok else 'CHUA CO, de dot sau'}" for s, ok in v.items()))
one = lambda p: (sorted(glob.glob(f"{INPUT}/**/{p}", recursive=True)) or [None])[0]
states = {}
for corpus, folder in (("popbutfy", "eval_pairs"), ("nus48e", "eval_pairs_nus48e")):
    pairs = one(f"{folder}/pairs_{corpus}.tsv")
    if not pairs:
        print(f"{corpus}: khong co {folder}, bo qua")
        continue
    cmd = f"{sys.executable} -m scaling.infer --corpus {corpus} --eval_dir {Path(pairs).parent}"
    if corpus == "popbutfy":
        pack, pb = one("inference_pack/pairs.csv"), one("popbutfy/data")
        assert pack and pb, f"PopBuTFy can inference_pack ({pack}) va popbutfy/data ({pb})"
        cmd += f" --pack {Path(pack).parent} --pb_root {pb}"
    old = [str(Path(p).parent) for p in glob.glob(f"{INPUT}/**/freesvc_eval/{corpus}/infer/infer_meta.json", recursive=True)]
    out = WORK / "freesvc_eval" / corpus / "infer"
    sh(f"{cmd} --runs {' '.join(map(str, picked))} --which all --ref_modes {REF_MODES[corpus]} "
       f"--skip_from {' '.join(old)} --out {out} --deadline_unix {T0 + 11 * 3600} --max_gb 9")
    states[corpus] = json.loads((out / "STATUS.json").read_text())["state"]
assert states, "chua gan output 05 nao"
for c, s in states.items():
    print(f"\n{c}: {s}, so file moi checkpoint trong output nay:")
    for f in sorted((WORK / "freesvc_eval" / c / "infer" / "rows").glob("*.jsonl")):
        print(f"  {f.stem:<22} {sum(1 for _ in open(f))}")
if len(states) < 2:
    print("CHI CO MOT TAP TEST: tap con lai chua gan du input")
if set(states.values()) != {"done"}:
    print("CHUA XONG: luu version, gan output nay vao roi chay lai.")
else:
    print("XONG dot nay:", ", ".join(sorted(have)))
