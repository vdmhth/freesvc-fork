# %% [markdown]
# # FreeSVC · 05 convert tap test HT1 (offline, GPU)
#
# **Input:** output 00_code, `freesvc-offline-assets`, output 5_prep_testset (co `ht1_testset/`), moi output 02_train
# cua HT1. Khong gan danh sach clip nao khac. Lan sau gan them output cu cua chinh notebook nay: cap da convert
# voi cung checkpoint thi khong lam lai.

# %%
LIMIT = 5                    # chay thu: 5 cap dau moi tap; 0 = het
SYSTEMS = ["freesvc", "freesvc-release"]     # freesvc-release: checkpoint cua tac gia, chi tap B
STEP = 250_000               # checkpoint cua run HT1

# %%
# <<nb_common>>

# %%
look = lambda p: [Path(x) for x in sorted(glob.glob(f"{INPUT}/**/{p}", recursive=True))]
tests = [p.parent for p in look("ht1_testset/testset.json")]
assert len(tests) == 1, f"can dung mot output 5_prep_testset, thay {tests}"
ckpts = {"freesvc": [f for d in found["runs"] if d.name == "HT1" and d.parent.name == "runs"
                     for f in (d / "snapshots").glob(f"G_{STEP:07d}.pth")],
         "freesvc-release": look("freesvc_release/G_00014_0225000.pth")}
old = " ".join(str(p.parent) for p in look("ht1_infer/infer_meta.json"))
OUT = WORK / "ht1_infer"
for name in SYSTEMS:
    if not ckpts[name]:
        print(f"{name}: BO QUA, chua gan checkpoint" + (f" buoc {STEP}" if name == "freesvc" else " (output 00_code)"))
        continue
    sh(f"{sys.executable} -m scaling.convert_ht1 --testset {tests[0]} --system {name} --checkpoint {ckpts[name][-1]} "
       f"--out {OUT} --skip_from {old} --limit {LIMIT} --deadline_unix {T0 + 11 * 3600}")
assert OUT.exists(), "chua convert duoc he thong nao"
sh(f"cat {OUT}/STATUS.json; du -sh {OUT}")
