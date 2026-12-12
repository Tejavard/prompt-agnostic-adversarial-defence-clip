"""Prompt-ensemble contrastive loss and teacher regulariser."""
import torch
import torch.nn.functional as F


def prompt_logits(img_feats: torch.Tensor, text_feats: torch.Tensor,
                  logit_scale: float = 100.0) -> torch.Tensor:
    """img_feats [B, D], text_feats [N, C, D] -> logits [B, N, C]."""
    return logit_scale * torch.einsum("bd,ncd->bnc", img_feats, text_feats)


def ensemble_loss(img_feats, text_feats, labels, logit_scale=100.0):
    """Average cross-entropy over all N prompt templates.

        L_ens = (1/N) * sum_n CE( s * <f(x), T_n^T>, y )

    Because every template contributes equally, the encoder cannot reach a
    low loss by being correct for only one particular wording.
    Returns (scalar loss, per-sample loss [B]) -- the per-sample version is
    what the ensemble-guided attack maximises.
    """
    logits = prompt_logits(img_feats, text_feats, logit_scale)       # [B, N, C]
    B, N, C = logits.shape
    ce = F.cross_entropy(logits.reshape(B * N, C),
                         labels.repeat_interleave(N), reduction="none")
    per_sample = ce.view(B, N).mean(dim=1)
    return per_sample.mean(), per_sample


def teacher_regulariser(student_clean_feats, teacher_clean_feats):
    """1 - cosine similarity between student and frozen-teacher clean features."""
    return (1.0 - (student_clean_feats * teacher_clean_feats).sum(-1)).mean()
