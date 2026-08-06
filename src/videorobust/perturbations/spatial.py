"""Spatial perturbations: Gaussian blur and occlusion.

Implemented with NumPy only (separable convolution) so the core library has no
OpenCV/scipy dependency. For production-scale pipelines you may swap the
kernels for OpenCV equivalents — the public API is the place to do it.
"""

from __future__ import annotations

import numpy as np

from .base import Perturbation


def gaussian_kernel1d(sigma: float, radius: int | None = None) -> np.ndarray:
    """Normalised 1-D Gaussian kernel."""
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    if radius is None:
        radius = max(1, round(3 * sigma))
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    k = np.exp(-(x**2) / (2 * sigma**2))
    return (k / k.sum()).astype(np.float32)


def _convolve_along_axis(arr: np.ndarray, kernel: np.ndarray, axis: int) -> np.ndarray:
    """Apply 1-D ``kernel`` to every slice of ``arr`` along ``axis``.

    Uses edge padding so the output shape equals the input shape. Vectorised
    via ``np.apply_along_axis`` — fine at clip scale; swap for OpenCV
    ``GaussianBlur`` when processing full datasets.
    """
    pad = len(kernel) // 2
    pad_width = [(0, 0)] * arr.ndim
    pad_width[axis] = (pad, pad)
    padded = np.pad(arr, pad_width, mode="edge")
    moved = np.moveaxis(padded, axis, -1)
    flat = moved.reshape(-1, moved.shape[-1])
    out = np.apply_along_axis(lambda v: np.convolve(v, kernel, mode="valid"), 1, flat)
    return np.moveaxis(out.reshape(moved.shape[:-1] + (arr.shape[axis],)), -1, axis)


def gaussian_blur_frames(frames: np.ndarray, sigma: float) -> np.ndarray:
    """Blur every frame independently (no temporal mixing)."""
    if sigma <= 0:
        return frames.copy()
    kernel = gaussian_kernel1d(sigma)
    frames = np.array(frames, dtype=np.float32, copy=True)  # never mutate caller's array
    for t in range(frames.shape[0]):
        img = frames[t]  # (H, W, C)
        img = _convolve_along_axis(img, kernel, axis=0)
        img = _convolve_along_axis(img, kernel, axis=1)
        frames[t] = img
    return np.clip(frames, 0.0, 1.0)


def occlude_frames(
    frames: np.ndarray,
    box_size: int,
    rng: np.random.Generator,
    *,
    top_left: tuple[int, int] | None = None,
    value: float = 0.0,
) -> np.ndarray:
    """Fill a square ``box_size`` patch in every frame (same location)."""
    if box_size <= 0:
        return frames.copy()
    _, h, w, _ = frames.shape
    box = min(box_size, h, w)
    if top_left is None:
        y = int(rng.integers(0, h - box + 1))
        x = int(rng.integers(0, w - box + 1))
    else:
        y, x = top_left
    out = frames.copy()
    out[:, y : y + box, x : x + box, :] = value
    return out


class GaussianBlur(Perturbation):
    """Per-frame Gaussian blur. ``intensity`` = sigma in pixels."""

    name = "gaussian_blur"
    kind = "spatial"
    default_intensities = (1.0, 2.0, 4.0, 8.0)

    def apply(self, frames, intensity, rng=None):
        return gaussian_blur_frames(frames, sigma=float(intensity))


class Occlusion(Perturbation):
    """Random static occlusion patch.

    ``intensity`` = fraction of the frame's side used as patch side
    (e.g. ``0.3`` fills a ~30%-of-width square).
    """

    name = "occlusion"
    kind = "spatial"
    default_intensities = (0.15, 0.25, 0.35)

    def apply(self, frames, intensity, rng):
        h, w = frames.shape[1], frames.shape[2]
        box = max(1, round(float(intensity) * min(h, w)))
        return occlude_frames(frames, box, rng)
