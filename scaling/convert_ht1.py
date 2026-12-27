"""Convert tap test HT1 (dinh dang chung cua 4 model, ht1_io.py nam trong output 5_prep_testset).

    python -m scaling.convert_ht1 --testset .../ht1_testset --system freesvc --checkpoint G_0250000.pth --out OUT/ht1_infer

He thong: "freesvc" (run HT1) va "freesvc-release" (G_00014_0225000.pth cua tac gia, chi tap B).
Nhu scripts/inference_online_spk.py: F0 RMVPE cat o 800 Hz, giong dich la embedding ECAPA2. Khac: dung dung mot clip
tham chieu moi cap, va F0 nhan 2^(key/12) theo cot key.
"""
import argparse
import sys
from functools import lru_cache

import numpy as np
import torch

import cpu_compat
from scaling.common import HOP, SR
from scaling.infer import F0_CLIP, build_model, load_audio

SETTINGS = dict(model="FreeSVC", sr=SR, f0="rmvpe", f0_clip_hz=F0_CLIP, speaker="ECAPA2, 1 clip", lang="english")


def load(path, device):
    """Checkpoint cua tac gia khac fork o hai cho, nhan ra tu state_dict de chay dung nhu luc no duoc train:

    - config cua ho ghi `resblock: 1` (so), code so sanh voi '1' (chu) nen HiFi-GAN dung ResBlock2;
    - chua doi 24 kHz ve 16 kHz truoc ECAPA2, encoder nhan thang audio 24 kHz.
      (scripts/preprocess_spk.py cua ho lai doc 16 kHz; thu 9 cap giong noi thi 24 kHz ra giong dich hon.)
    """
    sd = torch.load(path, map_location="cpu", weights_only=False)["model"]
    second = "dec.resblocks.0.convs.0.bias" in sd
    net, lang = build_model(device, *(["model.resblock=2"] if second else []))
    if "_spk_resampler.kernel" not in sd:
        net._spk_resampler = None
    net.load_state_dict(sd, strict=True)
    print(f"{path}: ResBlock{2 if second else 1}, ECAPA2 nhan audio {16 if net._spk_resampler else 24} kHz", flush=True)
    return net.eval(), lang


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--testset", required=True)
    ap.add_argument("--system", required=True, choices=["freesvc", "freesvc-release"])
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--skip_from", nargs="*", default=[], help="output cu cua notebook convert")
    ap.add_argument("--limit", type=int, default=0, help="chi N cap dau moi tap (0: het)")
    ap.add_argument("--deadline_unix", type=float)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    sys.path.insert(0, a.testset)
    from ht1_io import Job
    job = Job(a.testset, a.out, a.system, a.checkpoint, skip_from=a.skip_from, limit=a.limit or None,
              deadline=a.deadline_unix, settings=SETTINGS)
    if not job.todo:
        return job.close()

    cpu_compat.activate_cpu_fallback()
    from models.f0_predictor import get_f0_predictor
    net, lang = load(a.checkpoint, a.device)
    rmvpe = get_f0_predictor("rmvpe", sampling_rate=SR, hop_length=HOP, device=a.device, threshold=0.05)
    wav = lambda y: torch.from_numpy(y)[None].to(a.device)

    @lru_cache(None)
    def source(path):                                      # mot nguon di voi nhieu giong dich
        y = load_audio(path)
        return y, np.clip(np.asarray(rmvpe.compute_f0(y), np.float32), 0, F0_CLIP)

    @lru_cache(None)
    def speaker(path):
        return net.get_spk_emb(y=wav(load_audio(path)))

    with torch.no_grad():
        for p in job:
            y, f0 = source(p["src"])
            pitch = torch.from_numpy(f0 * np.float32(2 ** (p["key"] / 12)))[None, None].to(a.device)
            pitch = torch.nn.functional.interpolate(pitch, size=round(len(y) / HOP), mode="nearest")
            g = speaker(p["ref"])
            torch.manual_seed(p["seed"])
            x = net.voice_conversion(y_src=wav(y), g_tgt=g, pitch_tgt=pitch, lang_id_src=lang)
            job.save(p, x[0, 0].float().cpu().numpy(), SR)
    job.close()


if __name__ == "__main__":
    main()
