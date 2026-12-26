"""Doc danh sach run dung chung voi HQ-SVC (scaling/splits/) va cac ham nho."""
import hashlib
import json
import os
import re
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SPLITS = REPO / "scaling" / "splits"
LANG = "english"
SR, HOP = 24000, 320
GRID = 25_000                   # khoang cach giua cac snapshot


def sha256(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_tsv(path):
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    head = lines[0].split("\t")
    return [dict(zip(head, l.split("\t"))) for l in lines[1:] if l]


def write_atomic(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def write_json(path, obj):
    write_atomic(path, json.dumps(obj, indent=2, ensure_ascii=False) + "\n")


def singer_dir(singer):
    """'GT:EN-Alto-1' -> 'GT_EN-Alto-1' (ten thu muc va ten ca si trong CSV)."""
    return re.sub(r"[^A-Za-z0-9-]+", "_", singer).strip("_")


def clip_name(clip_id):
    """Ten file khong trung: phan cuoi cua clip_id + hash cua ca clip_id."""
    tail = re.sub(r"[^A-Za-z0-9-]+", "_", clip_id.rsplit("/", 1)[-1]).strip("_")
    return f"{tail}_{sha256(clip_id)[:10]}"


def load_clips(splits=SPLITS):
    """clip_id -> dong cua clips.tsv, chi cac clip dung duoc (>= 2,1 s)."""
    clips = {r["clip_id"]: r for r in read_tsv(Path(splits) / "clips.tsv") if r["usable"] == "1"}
    dirs = {}
    for r in clips.values():
        assert dirs.setdefault(singer_dir(r["singer"]), r["singer"]) == r["singer"], \
            f"hai ca si trung ten thu muc: {r['singer']}"
    return clips


def load_run(name, splits=SPLITS):
    """(meta, run, danh sach clip_id), co kiem tra hash cua danh sach."""
    meta = json.loads((Path(splits) / "runs.json").read_text(encoding="utf-8"))
    assert meta["version"] == 2, f"{splits}: danh sach clip cua bo 46 ca si cu, can output 01_splits66"
    if name not in meta["runs"]:
        raise SystemExit(f"khong co run {name}; co: {', '.join(meta['runs'])}")
    run = meta["runs"][name]
    ids = [l for l in (Path(splits) / run["clips_file"]).read_text(encoding="utf-8").splitlines() if l]
    assert sha256("\n".join(ids) + "\n") == run["clips_sha256"], f"{run['clips_file']} khong khop runs.json"
    return meta, run, ids


def milestones(meta, run, steps):
    """(buoc cung epoch voi run tham chieu N100, cac buoc luu snapshot) cua mot run dai `steps` buoc."""
    ref = meta["runs"].get(meta.get("reference_run"), run)
    em = min(steps, max(1, round(steps * run["n_clips"] / ref["n_clips"])))
    if run.get("kind") == "compare":                       # HT1: khong co moc cung epoch
        em = steps
    return em, sorted(set(range(GRID, steps, GRID)) | {em, steps})


def wav_rel(clip):
    """Clip lead (root ms) giu nguyen <Singer>/<Singer>_<ID>.wav; GTSinger va PopBuTFy dat ten theo hash."""
    if clip["root"] == "ms":
        return f"{LANG}/{clip['relpath']}"
    return f"{LANG}/{singer_dir(clip['singer'])}/{clip_name(clip['clip_id'])}.wav"


def csv_line(clip, audio_dir):
    """path|language|speaker; loader tim F0 theo <language>/<speaker>/, nen speaker = ten thu muc."""
    rel = wav_rel(clip)
    return f"{audio_dir}/{rel}|{LANG}|{rel.split('/')[1]}"
