"""Hai encoder dong bang (ECAPA2, SPIN) co doi ket qua khi net_g.train() khong?

Code goc goi net_g.train() cho ca model nen dropout / BatchNorm trong encoder co the bat luc train.
Script nay chi do va in ra, khong sua gi:  python -m scaling.check_encoders
"""
import copy

import torch

import cpu_compat
from scaling.common import REPO


def probe(name, module, run):
    module.eval()
    with torch.no_grad():
        base, again = run(), run()
        before = [copy.deepcopy(b) for b in module.buffers()]
        module.train()
        noisy = run()
    moved = sum(not torch.equal(x, y) for x, y in zip(before, module.buffers()))
    rel = lambda y: float((y - base).norm() / base.norm())
    print(f"{name}: lech khi train() {rel(noisy):.3f} (hai lan eval() lech {rel(again):.1e}), buffer bi doi {moved}/{len(before)}")


def main():
    cpu_compat.activate_cpu_fallback()
    from models.content_extractors import SpinModelFeatureExtractor
    from models.speaker_encoders import ECAPA2SpeakerEncoder16k
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    t = torch.arange(3 * 16000, device=dev) / 16000
    torch.manual_seed(0)
    f0 = torch.linspace(150, 400, 8, device=dev)[:, None]
    y = sum(torch.sin(6.2832 * f0 * k * t) / k for k in range(1, 9)) * 0.1 + 0.003 * torch.randn(8, len(t), device=dev)
    spk = ECAPA2SpeakerEncoder16k(dev)
    probe("ECAPA2", spk, lambda: spk(y.clone()))
    spin = SpinModelFeatureExtractor(str(REPO / "models/spin/spin.yaml"), str(REPO / "models/spin/spin.ckpt")).to(dev)
    probe("SPIN", spin, lambda: spin.extract_features(y.clone()))


if __name__ == "__main__":
    main()
