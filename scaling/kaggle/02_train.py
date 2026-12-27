# %% [markdown]
# # FreeSVC · 02 train (offline, GPU)
#
# Chay lan luot cac run trong `RUNS`. **Input:** output 00_code, `freesvc-offline-assets`, `freesvc_24k`,
# danh sach clip (output 01_splits66 cua HQ-SVC). HT2 can them output 01_prepare cua `gt` va `pb`.
#
# 1. `PILOT = True`: chay 300 buoc cua run dau tien de kiem tra va do toc do.
# 2. `PILOT = False`: chay that. Het run nay sang run khac, tu dung sau 11 gio.
# 3. Bang cuoi con run chua xong thi luu version, gan output do vao va chay lai y nguyen. Chi can output moi nhat:
#    snapshot cua run da xong duoc chep sang (dong cuoi cua log bao neu con phai giu output cu).
#
# Nhieu tai khoan thi moi ban sao dat mot `RUNS` rieng, khong trung nhau.

# %%
RUNS = ["N010", "N075", "N100"]      # roi N025 N050, xong cac run N moi toi F
STEPS = 100_000                      # HT2: 100k; HT1: 250k
PILOT = True

# %%
# <<nb_common>>

# %%
def keep_finished(prev, out, max_gb=19.0, next_run_gb=6.5):
    """Chep snapshot cua cac run da xong tu output cu sang output nay, de output moi nhat co du checkpoint.
    Bo cap G/D (chi de train tiep). Het cho thi khong chep: run do chi nam o output cu."""
    sys.path.insert(0, str(REPO))
    from scaling.common import load_run
    size = lambda d: sum(f.stat().st_size for f in d.rglob("*") if f.is_file()) / 1e9
    for d in prev:
        info, st = json.loads((d / "run_info.json").read_text()), d / "STATUS.json"
        run, dst = info["run"], out / info["run"]
        if dst.exists() or not st.exists() or json.loads(st.read_text())["state"] != "done":
            continue
        if (info["steps"], info["clips_sha256"]) != (STEPS, load_run(run, REPO / "scaling" / "splits")[1]["clips_sha256"]):
            continue
        missing = [s for s in info["snapshot_steps"] if not (d / "snapshots" / f"G_{s:07d}.pth").is_file()]
        assert not missing, f"{d}: thieu snapshot {missing}"
        if (size(out) if out.exists() else 0) + size(d / "snapshots") + next_run_gb > max_gb:
            continue
        tmp = out.parent / "tmp_keep"
        shutil.rmtree(tmp, ignore_errors=True)
        shutil.copytree(d / "snapshots", tmp / "snapshots")
        for f in ("run_info.json", "STATUS.json"):
            shutil.copy2(d / f, tmp / f)
        out.mkdir(parents=True, exist_ok=True)
        tmp.rename(dst)
        print(f"{run}: da xong, chep {len(info['snapshot_steps'])} snapshot tu {d}", flush=True)


# %%
# train.py tu chay bang CPU khi khong co GPU, nen kiem tra truoc
sh(f"{sys.executable} -c \"import torch; assert torch.cuda.is_available(), 'chua bat GPU cho notebook'; "
   "print('GPU:', torch.cuda.device_count(), 'x', torch.cuda.get_device_name(0))\"")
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
    prev = [d for d in found["runs"] if d.parent.name == "runs"]
    keep_finished(prev, OUT)
    old = " ".join(map(str, prev))
    sh(f"{sys.executable} -m scaling.run_many --runs {' '.join(RUNS)} --prepared {prepared} --out {OUT} "
       f"--previous {old} --steps {STEPS} --deadline_unix {DEADLINE}")

# %%
if not PILOT:
    left = {str(d) for d in prev if not (OUT / d.name).exists()}
    print(f"VAN PHAI GIU VA GAN output cu, vi run nay khong co trong output moi: {sorted(left)}" if left else
          "Output nay co du moi run tu truoc toi gio: lan sau va luc convert chi can gan output nay.")
sh(f"ls -lh {OUT}/*/ {OUT}/*/snapshots; du -sh {OUT}")
