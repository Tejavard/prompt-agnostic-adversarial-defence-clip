"""Library of 80 text-prompt templates.

Templates are built by crossing 8 sentence frames with 10 "view" modifiers.
Mixing frames (syntax) and modifiers (domain / image style) gives the
vision encoder many different phrasings to stay robust against, including
phrasings that suit satellite imagery and textures.
"""
from typing import List

FRAMES = [
    "{m} of a {{}}.",
    "{m} of the {{}}.",
    "this is {m} of a {{}}.",
    "here is {m} of a {{}}.",
    "{m} that contains a {{}}.",
    "{m} featuring a {{}}.",
    "i took {m} of a {{}}.",
    "{m} showing a {{}}.",
]

MODIFIERS = [
    "a photo",
    "a blurry photo",
    "a low resolution photo",
    "a close-up photo",
    "a cropped photo",
    "a bright photo",
    "a dark photo",
    "a satellite image",
    "a texture sample",
    "a drawing",
]


def build_templates() -> List[str]:
    """Return the 80 templates; each has one '{}' slot for the class name."""
    return [f.format(m=m) for m in MODIFIERS for f in FRAMES]


TEMPLATES = build_templates()
assert len(TEMPLATES) == 80 and len(set(TEMPLATES)) == 80

# The single template used by the single-prompt baseline (TeCoA-style).
BASELINE_TEMPLATE = "a photo of a {}."
