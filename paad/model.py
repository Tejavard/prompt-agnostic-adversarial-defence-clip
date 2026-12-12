"""CLIP wrapper: frozen text side, trainable vision side, pixel-space input."""
import copy
from typing import List, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


class PixelSpaceEncoder(nn.Module):
    """Wraps a CLIP visual tower so that it accepts images in [0, 1].

    Attacks are defined in pixel space, so the normalisation has to live
    inside the model, otherwise the epsilon-ball would be measured in the
    wrong units.
    """

    def __init__(self, visual: nn.Module):
        super().__init__()
        self.visual = visual
        self.register_buffer("mean", torch.tensor(CLIP_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(CLIP_STD).view(1, 3, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.visual((x - self.mean) / self.std)
        return F.normalize(feats, dim=-1)


def load_clip(name: str = "ViT-B-32", pretrained: str = "openai", device="cpu"):
    """Load a CLIP model through open_clip (OpenAI weights by default)."""
    import open_clip

    model, _, _ = open_clip.create_model_and_transforms(name, pretrained=pretrained)
    tokenizer = open_clip.get_tokenizer(name)
    model.to(device).eval()
    return model, tokenizer


@torch.no_grad()
def precompute_text_features(model, tokenizer, class_names: Sequence[str],
                             templates: Sequence[str], device="cpu",
                             chunk: int = 1024) -> torch.Tensor:
    """Encode every (template, class) pair once with the frozen text tower.

    Returns a tensor of shape [N_templates, N_classes, D], L2-normalised.
    """
    model.eval()
    out: List[torch.Tensor] = []
    for t in templates:
        texts = [t.format(c) for c in class_names]
        feats = []
        for i in range(0, len(texts), chunk):
            tok = tokenizer(texts[i:i + chunk]).to(device)
            feats.append(F.normalize(model.encode_text(tok), dim=-1))
        out.append(torch.cat(feats, 0))
    return torch.stack(out, 0)


def make_teacher(student: nn.Module) -> nn.Module:
    """Frozen copy of the original encoder, used for clean-feature regularisation."""
    teacher = copy.deepcopy(student).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    return teacher
