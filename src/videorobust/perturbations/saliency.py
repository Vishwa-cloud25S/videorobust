"""Saliency-guided (localised) perturbations and their random-window baseline.

This module encodes the core idea of the dissertation this library grew out
of: corrupting the regions a model *actually relies on* (as identified by a
saliency method such as Grad-CAM) is far more damaging than corrupting random
regions of the same size.

A saliency map is a per-frame ``(H, W)`` array of non-negative importance
scores. Any function ``clip -> (T, H, W)`` can be plugged in — Grad-CAM,
attention roll-out, or the cheap motion-based proxy provided here for demos.
"""

from __future__ import annotations

import numpy as np

from .base import Perturbation
from .spatial import gaussian_blur_frames

# ---------------------------------------------------------------------------
# Saliency helpers
# ---------------------------------------------------------------------------


def motion_saliency(frames: np.ndarray) -> np.ndarray:
    """Cheap saliency proxy: mean absolute temporal frame difference.

    Returns a ``(T, H, W)`` map. The first frame reuses frame 1's map. Useful
    for demos/tests; for research use, pass a Grad-CAM function instead.
    """
    diffs = np.abs(np.diff(frames, axis=0)).mean(axis=-1)  # (T-1, H, W)
    first = diffs[:1] if len(diffs) else np.zeros((1, *frames.shape[1:3]), np.float32)
    sal = np.concatenate([first, diffs], axis=0).astype(np.float32)
    return sal


def best_window(saliency: np.ndarray, win_h: int, win_w: int) -> tuple[int, int]:
    """``(y, x)`` of the top-left corner of the ``win_h`` x ``win_w`` window
    whose summed saliency is maximal. Uses an integral image; O(H*W)."""
    saliency = np.asarray(saliency, dtype=np.float64)
    h, w = saliency.shape
    win_h, win_w = min(win_h, h), min(win_w, w)
    integral = saliency.cumsum(axis=0).cumsum(axis=1)
    integral = np.pad(integral, ((1, 0), (1, 0)))  # zero row/col for easy slicing

    y0 = np.arange(0, h - win_h + 1)
    x0 = np.arange(0, w - win_w + 1)
    # window sum = I[y+h', x+w'] - I[y, x+w'] - I[y+h', x] + I[y, x]
    sums = (
        integral[np.ix_(y0 + win_h, x0 + win_w)]
        - integral[np.ix_(y0, x0 + win_w)]
        - integral[np.ix_(y0 + win_h, x0)]
        + integral[np.ix_(y0, x0)]
    )
    flat_idx = int(np.argmax(sums))
    y, x = np.unravel_index(flat_idx, sums.shape)
    return int(y), int(x)


def window_mean_saliency(saliency_tp: np.ndarray) -> np.ndarray:
    """Average a per-frame saliency stack over time → single ``(H, W)`` map."""
    return np.asarray(saliency_tp, dtype=np.float32).mean(axis=0)


# ---------------------------------------------------------------------------
# Perturbations
# ---------------------------------------------------------------------------


def _apply_windowwise(
    frames: np.ndarray,
    win_mask: tuple[int, int, int],  # (y, x, box)
    mode: str,
    sigma: float,
    value: float = 0.0,
) -> np.ndarray:
    """Apply blur/occlusion only inside the window of every frame."""
    y, x, box = win_mask
    out = frames.copy()
    sub = frames[:, y : y + box, x : x + box, :]
    if mode == "blur":
        sub = gaussian_blur_frames(sub, sigma=sigma)
    elif mode == "occlusion":
        sub = np.full_like(sub, value)
    else:  # pragma: no cover - defensive
        raise ValueError(f"unknown window mode: {mode}")
    out[:, y : y + box, x : x + box, :] = sub
    return out


class SaliencyGuidedPerturbation(Perturbation):
    """Blur or occlude the *most salient* window of the clip.

    Parameters
    ----------
    mode:
        ``"blur"`` or ``"occlusion"``.
    saliency_fn:
        ``frames (T,H,W,C) -> (T,H,W)`` importance maps, e.g. a Grad-CAM
        bridge for a real model. Defaults to :func:`motion_saliency`.
    window_frac:
        Window side as a fraction of ``min(H, W)``.
    """

    kind = "localised"
    default_intensities = (2.0, 4.0, 8.0)  # sigma for blur

    def __init__(self, mode: str = "blur", saliency_fn=None, window_frac: float = 0.3):
        if mode not in ("blur", "occlusion"):
            raise ValueError("mode must be 'blur' or 'occlusion'")
        self.mode = mode
        self.saliency_fn = saliency_fn or motion_saliency
        self.window_frac = window_frac
        self.name = f"saliency_{mode}"

    def apply(self, frames, intensity, rng=None):
        h, w = frames.shape[1], frames.shape[2]
        box = max(1, round(self.window_frac * min(h, w)))
        sal = window_mean_saliency(self.saliency_fn(frames))
        y, x = best_window(sal, box, box)
        sigma = float(intensity) if self.mode == "blur" else 0.0
        return _apply_windowwise(frames, (y, x, box), self.mode, sigma)


class RandomWindowPerturbation(Perturbation):
    """Baseline: same window as :class:`SaliencyGuidedPerturbation` but at a
    uniformly random location. The paired control condition of the
    dissertation's localised-vs-random design."""

    kind = "localised"
    default_intensities = (2.0, 4.0, 8.0)

    def __init__(self, mode: str = "blur", window_frac: float = 0.3):
        if mode not in ("blur", "occlusion"):
            raise ValueError("mode must be 'blur' or 'occlusion'")
        self.mode = mode
        self.window_frac = window_frac
        self.name = f"random_{mode}"

    def apply(self, frames, intensity, rng):
        h, w = frames.shape[1], frames.shape[2]
        box = max(1, round(self.window_frac * min(h, w)))
        y = int(rng.integers(0, h - box + 1))
        x = int(rng.integers(0, w - box + 1))
        sigma = float(intensity) if self.mode == "blur" else 0.0
        return _apply_windowwise(frames, (y, x, box), self.mode, sigma)
