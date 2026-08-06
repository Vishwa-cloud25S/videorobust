"""Synthetic clip generator.

Produces a tiny labelled video dataset on the fly — no downloads, no GPU —
so the demo, the tests and CI can exercise the full evaluation pipeline.

Design: the class signal lives entirely in a **small moving object** (a
coloured square) on a uniform dark background. Each class has a distinct
object colour *and* motion pattern. Because the informative region is small,
the dataset reproduces the dissertation's key phenomenon: corruptions aimed
at the salient region hurt far more than equally-sized random corruptions.
"""

from __future__ import annotations

import numpy as np

from .video import VideoClip

#: class → (object colour RGB, motion pattern); background is class-neutral
_CLASS_SPECS = (
    ((0.85, 0.15, 0.15), "left_to_right"),
    ((0.15, 0.85, 0.15), "top_to_bottom"),
    ((0.15, 0.15, 0.85), "centre_flicker"),
)

BACKGROUND = 0.15


def make_clip(label: int, *, t: int = 8, h: int = 24, w: int = 24,
              seed: int = 0, n_classes: int = 3) -> np.ndarray:
    """One synthetic clip of shape ``(t, h, w, 3)``."""
    rng = np.random.default_rng(seed)
    colour, pattern = _CLASS_SPECS[label % len(_CLASS_SPECS)]
    frames = np.empty((t, h, w, 3), np.float32)
    box = max(3, min(h, w) // 4)

    for i in range(t):
        bg = np.full((h, w, 3), BACKGROUND, np.float32)
        bg += rng.normal(0, 0.02, bg.shape).astype(np.float32)
        if pattern == "left_to_right":
            y, x = (h - box) // 2, round(i / max(t - 1, 1) * (w - box))
        elif pattern == "top_to_bottom":
            y, x = round(i / max(t - 1, 1) * (h - box)), (w - box) // 2
        else:  # centre_flicker
            y, x = (h - box) // 2, (w - box) // 2
        gain = 1.0 if pattern != "centre_flicker" else (1.0 if i % 2 == 0 else 0.4)
        bg[y : y + box, x : x + box, :] = np.array(colour, np.float32) * gain
        frames[i] = np.clip(bg, 0.0, 1.0)
    return frames


def make_dataset(n_per_class: int = 4, *, n_classes: int = 3, t: int = 8,
                 h: int = 24, w: int = 24, seed: int = 0) -> list[VideoClip]:
    """A balanced synthetic dataset of :class:`VideoClip` objects."""
    clips: list[VideoClip] = []
    for label in range(n_classes):
        for i in range(n_per_class):
            frames = make_clip(label, t=t, h=h, w=w, seed=seed + label * 1000 + i,
                               n_classes=n_classes)
            clips.append(VideoClip(frames=frames, label=label,
                                   name=f"class{label}_clip{i}"))
    return clips
