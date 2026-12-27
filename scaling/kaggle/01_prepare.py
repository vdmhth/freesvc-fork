# %% [markdown]
# # FreeSVC · 01 prepare (offline, GPU)
#
# Wav 24 kHz mono PCM16 va F0 RMVPE. Gan output 00_code va `freesvc-offline-assets`, them:
#
# - `SHARDS = ["gt", "pb"]` (HT2): output 01_splits66 cua HQ-SVC, dataset GTSinger va PopBuTFy goc.
#   GTSinger da doi ten thu muc thi de file remap (`*renamed*.csv`, cot old,new) trong cung dataset.
#   Ten dataset khong quan trong, notebook tu tim theo ten file.
# - `SHARDS = ["lead"]` (HT1 va HT2, khoang 14 GB): lead_part1 va lead_part2.

# %%
SHARDS = ["gt", "pb"]

# %%
# <<nb_common>>

# %%
# GTSinger tren Kaggle da doi ten thu muc bai (khoang trang, ' va dau hoi thanh _), con danh sach clip van ghi ten goc.
# Doc file remap (cot old,new) nam cung dataset roi dung cay symlink mang ten goc; audio khong bi sua hay chep lai.
import csv


def gt_original_names(dst=Path("/tmp/gtsinger")):
    singers = {"EN-Alto-1", "EN-Alto-2", "EN-Tenor-1"}
    bases, maps = [], []
    for d, sub, files in os.walk(INPUT, followlinks=True):
        for f in files:
            if f.endswith(".csv") and "rename" in f.lower():
                rows = list(csv.DictReader(open(Path(d) / f, encoding="utf-8-sig")))
                if rows and {"old", "new"} <= set(rows[0]):
                    maps.append((Path(d) / f, rows))
        if singers <= set(sub):
            bases.append(Path(d))
            sub[:] = [s for s in sub if s not in singers]
    assert len(bases) == 1, f"can dung 1 thu muc chua {sorted(singers)}, thay {[str(b) for b in bases]}"
    assert len(maps) <= 1, f"co nhieu file remap: {[str(m[0]) for m in maps]}"
    if not maps:
        print("khong thay file remap: dung ten nhu trong dataset", flush=True)
        return bases[0]
    tail = lambda p: tuple(p.strip("/").split("/")[-3:])          # ca si / ky thuat / bai
    old_of = {tail(r["new"]): tail(r["old"]) for r in maps[0][1]}
    assert len(old_of) == len(maps[0][1]), "file remap co hai bai doi ve cung mot ten"
    shutil.rmtree(dst, ignore_errors=True)
    used = set()
    for song in (p for s in sorted(singers) for p in sorted((bases[0] / s).glob("*/*")) if p.is_dir()):
        new = song.relative_to(bases[0]).parts
        link = dst.joinpath(*old_of.get(new, new))
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(song, target_is_directory=True)
        used.add(new)
    lost = sorted("/".join(k) for k in set(old_of) - used)
    assert not lost, f"{len(lost)} bai trong file remap khong co trong dataset, vi du {lost[:3]}"
    print(f"GTSinger: {bases[0]}, {len(used)} thu muc bai, {len(old_of)} bai doi lai ten goc theo {maps[0][0].name}", flush=True)
    return dst

# %%
for shard in SHARDS:
    OUT = WORK / ("freesvc_24k" if shard == "lead" else f"prepared/{shard}")
    if shard == "lead":
        assert found["lead"], "chua gan output tach lead"
        want = next(p for p in (d / "manifest" / "name_map.csv" for d in found["lead"]) if p.exists())
        args = f"--src {' '.join(map(str, found['lead']))} --want {want}"
    else:
        only("splits", "output 01_splits66 cua HQ-SVC")
        root = gt_original_names() if shard == "gt" else INPUT
        args = f"--shard {shard} --root {root}"
    sh(f"{sys.executable} -m scaling.prepare {args} --out {OUT}")
    sh(f"cat {OUT}/prep_info.json; du -sh {OUT}")
