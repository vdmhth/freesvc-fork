# %% [markdown]
# # FreeSVC · 02 train (offline, GPU)
#
# Chay lan luot cac run trong `RUNS`. **Input:** output 00_code, `freesvc-offline-assets`, `freesvc_24k`,
# danh sach clip (output 01_splits66 cua HQ-SVC). HT2 can them output 01_prepare cua `gt` va `pb`.
#
# 1. `PILOT = True`: chay 300 buoc cua run dau tien de kiem tra va do toc do.
# 2. `PILOT = False`: chay that. Het run nay sang run khac, tu dung sau 11 gio.
# 3. Bang cuoi con run chua xong thi luu version, gan output do vao (giu ca cac output cu) va chay lai y nguyen.
#
# Nhieu tai khoan thi moi ban sao dat mot `RUNS` rieng, khong trung nhau.

# %%
RUNS = ["N010", "N100", "F010"]      # roi N025 N050 F025 F050 | N010-s2 N100-s2 | N000 N075 F075
STEPS = 100_000                      # HT2: 100k; HT1: 250k
PILOT = True

# %%
# <<nb_common>>
sh(f"{sys.executable} -c 'import hydra, s3prl, pytorch_lightning, librosa, parselmouth'")

# %%
only("splits", "output 01_splits66 cua HQ-SVC")
prepared = " ".join(map(str, found["prepared"]))
assert prepared, "chua gan freesvc_24k"
DEADLINE = T0 + 11 * 3600
OUT = WORK / ("pilot" if PILOT else "runs")
if PILOT:
    sh(f"{sys.executable} -m scaling.check_encoders 2>&1 | grep 'lech khi'")
    sh(f"{sys.executable} -m scaling.run --run {RUNS[0]} --prepared {prepared} --out {OUT} --deadline_unix {DEADLINE} "
       "--steps 300 -- train.valid_steps_interval=150 train.save_steps_interval=300 train.log_interval=50")
else:
    old = " ".join(str(d) for d in found["runs"] if d.parent.name == "runs")
    sh(f"{sys.executable} -m scaling.run_many --runs {' '.join(RUNS)} --prepared {prepared} --out {OUT} "
       f"--previous {old} --steps {STEPS} --deadline_unix {DEADLINE}")

# %%
sh(f"ls -lh {OUT}/*/ {OUT}/*/snapshots; du -sh {OUT}")
