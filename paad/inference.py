"""Confidence-weighted multi-prompt inference."""
import torch
import torch.nn as nn
from .losses import prompt_logits


def confidence_weighted_probs(logits: torch.Tensor, temperature: float = 1.0,
                              mode: str = "maxprob"):
    """logits [B, N, C] -> combined class probabilities [B, C] and weights [B, N].

    For prompt n the confidence c_n is the largest softmax probability (or one
    minus the normalised entropy). Weights are w_n = c_n / sum_m c_m, so a
    prompt that is unsure -- which is what an attack tends to cause -- is
    automatically down-weighted.  The final score is sum_n w_n * p_n.
    """
    probs = torch.softmax(logits / temperature, dim=-1)               # [B, N, C]
    if mode == "maxprob":
        conf = probs.max(dim=-1).values                               # [B, N]
    elif mode == "entropy":
        C = probs.shape[-1]
        ent = -(probs * torch.log(probs.clamp_min(1e-12))).sum(-1)
        conf = 1.0 - ent / torch.log(torch.tensor(float(C)))
    elif mode == "uniform":
        conf = torch.ones(probs.shape[:2], device=probs.device)
    else:
        raise ValueError(mode)
    w = conf / conf.sum(dim=1, keepdim=True).clamp_min(1e-12)         # [B, N]
    return torch.einsum("bn,bnc->bc", w, probs), w


class PAADClassifier(nn.Module):
    """Image in [0,1] -> log of the combined class probabilities.

    Returning log-probabilities lets standard attack tooling (PGD, AutoAttack)
    treat the whole ensemble as one differentiable classifier, so evaluation
    attacks the full defended pipeline, not only a single prompt.
    """

    def __init__(self, encoder, text_feats, logit_scale=100.0,
                 temperature=1.0, mode="maxprob"):
        super().__init__()
        self.encoder = encoder
        self.register_buffer("text_feats", text_feats)
        self.logit_scale, self.temperature, self.mode = logit_scale, temperature, mode

    def forward(self, x):
        logits = prompt_logits(self.encoder(x), self.text_feats, self.logit_scale)
        probs, _ = confidence_weighted_probs(logits, self.temperature, self.mode)
        return torch.log(probs.clamp_min(1e-12))
