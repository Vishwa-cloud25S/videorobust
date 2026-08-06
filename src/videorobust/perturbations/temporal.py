"""Temporal perturbations: frame dropout and frame shuffling.

Both keep the output length ``T`` unchanged so downstream models still receive
their expected temporal receptive field — dropout replaces dropped frames
with the nearest surviving frame, shuffling permutes frames locally.
"""

from __future__ import annotations

import numpy as np

from .base import Perturbation


def dropout_frames(frames: np.ndarray, rate: float, rng: np.random.Generator) -> np.ndarray:
    """Drop ``rate`` fraction of frames, duplicating nearest survivors."""
    if not 0.0 <= rate < 1.0:
        raise ValueError("rate must be in [0, 1)")
    t = frames.shape[0]
    if rate == 0.0 or t == 1:
        return frames.copy()
    n_keep = max(1, round(t * (1.0 - rate)))
    kept = np.sort(rng.choice(t, size=n_keep, replace=False))
    # map every output index to the nearest kept frame index
    nearest = kept[np.abs(np.arange(t)[None, :] - kept[:, None]).argmin(axis=0)]
    return frames[nearest].copy()


def shuffle_frames(frames: np.ndarray, window: int, rng: np.random.Generator) -> np.ndarray:
    """Shuffle frames within non-overlapping windows of size ``window``."""
    if window <= 1:
        return frames.copy()
    out = frames.copy()
    t = frames.shape[0]
    for start in range(0, t, window):
        seg = out[start : start + window]
        rng.shuffle(seg, axis=0)
        out[start : start + window] = seg
    return out


class FrameDropout(Perturbation):
    """Random temporal frame dropout. ``intensity`` = drop rate in [0, 1)."""

    name = "frame_dropout"
    kind = "temporal"
    default_intensities = (0.2, 0.4, 0.6, 0.8)

    def apply(self, frames, intensity, rng):
        return dropout_frames(frames, rate=float(intensity), rng=rng)


class FrameShuffle(Perturbation):
    """Local frame shuffling. ``intensity`` = window size in frames."""

    name = "frame_shuffle"
    kind = "temporal"
    default_intensities = (4.0, 8.0, 16.0)

    def apply(self, frames, intensity, rng):
        return shuffle_frames(frames, window=max(2, int(intensity)), rng=rng)
