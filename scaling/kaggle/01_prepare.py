# %% [markdown]
# # FreeSVC · 01 prepare (offline, GPU)
#
# Wav 24 kHz mono PCM16 va F0 RMVPE. Gan output 00_code va `freesvc-offline-assets`, them:
#
# - `SHARDS = ["gt", "pb"]` (HT2): output 01_splits66 cua HQ-SVC, dataset GTSinger va PopBuTFy goc.
#   Ten dataset khong quan trong, notebook tu tim theo ten file.
# - `SHARDS = ["lead"]` (HT1 va HT2, khoang 14 GB): lead_part1 va lead_part2.

# %%
SHARDS = ["gt", "pb"]

# %%
# <<nb_common>>

# %%
for shard in SHARDS:
    OUT = WORK / ("freesvc_24k" if shard == "lead" else f"prepared/{shard}")
    if shard == "lead":
        assert found["lead"], "chua gan output tach lead"
        want = next(p for p in (d / "manifest" / "name_map.csv" for d in found["lead"]) if p.exists())
        args = f"--src {' '.join(map(str, found['lead']))} --want {want}"
    else:
        only("splits", "output 01_splits66 cua HQ-SVC")
        args = f"--shard {shard} --root {INPUT}"
    sh(f"{sys.executable} -m scaling.prepare {args} --out {OUT}")
    sh(f"cat {OUT}/prep_info.json; du -sh {OUT}")
