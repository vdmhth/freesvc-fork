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
# GTSinger tren Kaggle da doi ten thu muc bai (khoang trang, ' va dau hoi thanh _). Danh sach clip (clips.tsv) con ten cu, va
# vai ten trong do cung da bi doi mot phan. Nen khop tung bai theo ten rut gon (chi giu chu va so, them file remap old,new),
# roi dung cay symlink mang dung ten ma danh sach clip can. Audio khong bi sua hay chep lai.
import csv, re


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
    base = bases[0]
    key = lambda parts: tuple(re.sub("[^0-9A-Za-z]+", "_", p).strip("_") for p in parts)     # ca si / ky thuat / bai
    real = {}
    for p in (p for s in sorted(singers) for p in sorted((base / s).glob("*/*")) if p.is_dir()):
        assert real.setdefault(key(p.parts[-3:]), p) == p, f"hai thu muc cung ten rut gon: {p} va {real[key(p.parts[-3:])]}"
    for f, rows in maps:
        for r in rows:
            old, new = (key(r[c].strip("/").split("/")[-3:]) for c in ("old", "new"))
            if new in real:
                real.setdefault(old, real[new])
    with open(REPO / "scaling/splits/clips.tsv", encoding="utf-8", newline="") as f:
        rels = [r["relpath"] for r in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE)
                if r["shard"] == "gt" and r["usable"] == "1"]
    songs = sorted({tuple(r.split("/")[:3]) for r in rels})
    lost = [s for s in songs if key(s) not in real]
    for s in lost[:10]:
        near = [p.name for p in sorted((base / s[0] / s[1]).glob("*")) if p.name[:4].lower() == s[2][:4].lower()]
        print("khong thay bai", s, "| ten gan giong:", near)
    assert not lost, f"{len(lost)}/{len(songs)} bai trong danh sach clip khong co trong dataset"
    shutil.rmtree(dst, ignore_errors=True)
    for s in songs:
        link = dst.joinpath(*s)
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(real[key(s)], target_is_directory=True)
    miss = [r for r in rels if not (dst / r).is_file()]
    for r in miss[:5]:
        d = (dst / r).parent
        print("thieu file", r, "| trong", os.path.realpath(d), "co:", sorted(os.listdir(d))[:8] if d.is_dir() else "khong co thu muc nay")
    assert not miss, f"{len(miss)}/{len(rels)} clip GTSinger khong co file"
    print(f"GTSinger: {base}, du {len(rels)} clip trong {len(songs)} bai, "
          f"{sum(real[key(s)].name != s[2] for s in songs)} bai mang ten khac danh sach clip", flush=True)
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
