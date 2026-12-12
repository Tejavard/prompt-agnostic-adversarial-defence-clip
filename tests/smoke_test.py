"""Functional check of the PAAD pipeline with a tiny random encoder.

No CLIP weights or datasets are needed. It verifies shapes, that the PGD
perturbation stays inside the epsilon ball, that one training step lowers the
adversarial loss on a toy problem, and that confidence weights are valid.
It is NOT a benchmark and says nothing about real robustness.
Run:  python tests/smoke_test.py
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch, torch.nn as nn, torch.nn.functional as F
from paad.attacks import pgd_ensemble
from paad.inference import PAADClassifier, confidence_weighted_probs
from paad.losses import ensemble_loss, teacher_regulariser
from paad.model import make_teacher
from paad.prompts import TEMPLATES

torch.manual_seed(0)
B, C, D, N = 16, 5, 32, 8


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Flatten(), nn.Linear(3 * 16 * 16, 64), nn.ReLU(), nn.Linear(64, D))
    def forward(self, x):
        return F.normalize(self.net(x), dim=-1)

enc = Tiny()
text = F.normalize(torch.randn(N, C, D), dim=-1)          # [N, C, D]
x = torch.rand(B, 3, 16, 16); y = torch.randint(0, C, (B,))
eps = 8 / 255

assert len(TEMPLATES) == 80
xa = pgd_ensemble(enc, x, y, text, eps=eps, steps=5, logit_scale=20.0)
assert (xa - x).abs().max() <= eps + 1e-6 and xa.min() >= 0 and xa.max() <= 1
l_clean, _ = ensemble_loss(enc(x), text, y, 20.0)
l_adv, _ = ensemble_loss(enc(xa), text, y, 20.0)
print(f"ensemble loss clean={l_clean.item():.4f} adv={l_adv.item():.4f}")
assert l_adv >= l_clean - 1e-4, "attack should not reduce the loss"

teacher = make_teacher(enc)
opt = torch.optim.AdamW(enc.parameters(), lr=1e-2)
first = last = None
for i in range(60):
    xa = pgd_ensemble(enc, x, y, text, eps=eps, steps=2, logit_scale=20.0)
    enc.train()
    la, _ = ensemble_loss(enc(xa), text, y, 20.0)
    loss = la + 0.1 * teacher_regulariser(enc(x), teacher(x).detach())
    opt.zero_grad(); loss.backward(); opt.step()
    first = la.item() if i == 0 else first; last = la.item()
print(f"train adv loss: first={first:.4f} last={last:.4f}")
assert last < first

logits = 20.0 * torch.einsum("bd,ncd->bnc", enc(x), text)
for mode in ("maxprob", "entropy", "uniform"):
    p, w = confidence_weighted_probs(logits, mode=mode)
    assert torch.allclose(p.sum(1), torch.ones(B), atol=1e-4)
    assert torch.allclose(w.sum(1), torch.ones(B), atol=1e-4)
clf = PAADClassifier(enc, text, 20.0)
out = clf(x); assert out.shape == (B, C)
print("all smoke tests passed")
