# %% [markdown]
# # FreeSVC · 02 train (offline, GPU)
#
# Moi ban sao cua notebook chay mot run. **Input:** output 00_code, `freesvc-offline-assets`,
# `freesvc_24k`, danh sach clip (output 01_splits66 cua HQ-SVC; ban HT1 da nhung san).
# HT2 can them `prepared/gt` va `prepared/pb`.
#
# 1. `PILOT = True`: chay 300 buoc de kiem tra va do toc do.
# 2. `PILOT = False`: chay that, tu dung sau 11 gio.
# 3. Chua du buoc thi gan output cua lan truoc vao va chay lai, notebook tu tiep tuc.

# %%
RUN = "HT1"                  # HT1, hoac N010, F025... cua HT2
STEPS = 250_000              # HT1: 250k; HT2: 100k
PILOT = True

# %%
# <<nb_common>>
sh(f"{sys.executable} -c 'import hydra, s3prl, pytorch_lightning, librosa, parselmouth'")

# %%
prepared = " ".join(map(str, found["prepared"]))
assert prepared, "chua gan freesvc_24k"
OUT = WORK / ("pilot" if PILOT else "runs")
cmd = f"{sys.executable} -m scaling.run --run {RUN} --prepared {prepared} --out {OUT} --deadline_unix {T0 + 11 * 3600}"
if PILOT:
    sh(f"{sys.executable} -m scaling.check_encoders 2>&1 | grep 'lech khi'")
    cmd += " --steps 300 -- train.valid_steps_interval=150 train.save_steps_interval=300 train.log_interval=50"
else:
    old = [d for d in found["runs"] if d.name == RUN and d.parent.name == "runs"]
    step = lambda d: json.loads((d / "STATUS.json").read_text())["step"] if (d / "STATUS.json").exists() else 0
    cmd += f" --steps {STEPS}"
    if old and not (OUT / RUN / "run_info.json").exists():
        cmd += f" --resume_from {max(old, key=step)}"
sh(cmd)

# %%
sh(f"cat {OUT}/{RUN}/STATUS.json; ls -lh {OUT}/{RUN} {OUT}/{RUN}/snapshots; du -sh {OUT}")
