# %% [markdown]
# # FreeSVC · 01 prepare (offline, GPU)
#
# `SHARD = "lead"`: moi clip lead, dung cho HT1 va HT2 (khoang 14 GB). Gan output 00_code,
# `freesvc-offline-assets`, lead_part1 va lead_part2.
#
# `SHARD = "gt"` hoac `"pb"`: base GTSinger va dev PopBuTFy cua HT2. Gan them danh sach clip va audio goc.

# %%
SHARD = "lead"
ROOTS = {                    # giong 02_preprocess cua HQ-SVC
    "gt": "/kaggle/input/**/gtsinger-en/English",
    "pb": "/kaggle/input/**/popbutfy/data",
}

# %%
# <<nb_common>>

# %%
OUT = WORK / ("freesvc_24k" if SHARD == "lead" else f"prepared/{SHARD}")
if SHARD == "lead":
    assert found["lead"], "chua gan output tach lead"
    want = next(p for p in (d / "manifest" / "name_map.csv" for d in found["lead"]) if p.exists())
    args = f"--src {' '.join(map(str, found['lead']))} --want {want}"
else:
    root = glob.glob(ROOTS[SHARD], recursive=True)
    assert len(root) == 1, f"{ROOTS[SHARD]}: {root}"
    args = f"--shard {SHARD} --root {SHARD}={root[0]}"
sh(f"{sys.executable} -m scaling.prepare {args} --out {OUT}")
sh(f"cat {OUT}/prep_info.json; du -sh {OUT}")
