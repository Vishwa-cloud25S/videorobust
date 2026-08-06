"""Model adapters.

The evaluator talks to models through a minimal interface — a callable that
maps ``(T, H, W, C)`` float frames to a probability vector. This keeps the
library framework-agnostic: wrap a PyTorch I3D, a Keras model, an ONNX runtime
session, or a heuristic — all that matters is the contract.

:class:`TemplateVideoModel` is a tiny deterministic NumPy "model" used by the
demo and the test-suite so the whole pipeline runs on CPU in milliseconds.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class VideoClassifier(Protocol):
    """Interface expected by :class:`~videorobust.evaluate.RobustnessEvaluator`."""

    name: str

    def predict_proba(self, frames: np.ndarray) -> np.ndarray:
        """Return class probabilities for a single clip, shape ``(n_classes,)``."""
        ...


def clip_features(frames: np.ndarray) -> np.ndarray:
    """Hand-crafted clip descriptor, shape ``(15,)``:

    ``[rgb_mean(3), rgb_std(3), motion(4), motion_std(1), patch_rgb(3), brightness(1)]``
    where ``patch_rgb`` is a sharp luminance-weighted mean colour — the
    weights isolate the *most salient object* in the clip, which is exactly
    the region saliency-guided perturbations attack.
    """
    f = np.asarray(frames, dtype=np.float32)
    rgb_mean = f.mean(axis=(0, 1, 2))                      # (3,)
    rgb_std = f.std(axis=(0, 1, 2))                        # (3,)
    if f.shape[0] > 1:
        diff = np.abs(np.diff(f, axis=0)).mean(axis=-1)    # (T-1, H, W)
        thirds = np.array_split(diff, 3, axis=2)
        motion = np.array([diff.mean()] + [s.mean() for s in thirds], np.float32)  # (4,)
        motion_std = np.array([diff.std()], np.float32)    # (1,)
    else:
        motion = np.zeros(4, np.float32)
        motion_std = np.zeros(1, np.float32)
    # salient-patch colour: luminance^4 weights suppress the dark background
    lum = f.mean(axis=-1, keepdims=True)                   # (T, H, W, 1)
    weights = lum**8                                       # sharp salient-object weights
    norm = np.maximum(weights.sum(axis=(1, 2)), 1e-8)      # (T, 1)
    patch_rgb = ((f * weights).sum(axis=(1, 2)) / norm).mean(axis=0)  # (3,)
    brightness = np.array([lum.mean()], np.float32)        # (1,)
    return np.concatenate(
        [rgb_mean, rgb_std, motion, motion_std, patch_rgb, brightness]
    ).astype(np.float32)  # (15,)


class TemplateVideoModel:
    """Deterministic nearest-template classifier over :func:`clip_features`.

    Not meant to be accurate — meant to be *reproducible*. It gives the
    demo/tests a model whose behaviour under corruption can be asserted
    exactly, and shows contributors the adapter contract.
    """

    name = "template-nn"

    def __init__(self, n_classes: int = 3, seed: int = 0, temperature: float = 0.35):
        rng = np.random.default_rng(seed)
        self.n_classes = n_classes
        self.temperature = float(temperature)
        # Class-differentiated templates: class i gets a boosted salient-patch
        # colour slot (features 11-13 = patch R/G/B, mirroring the bundled
        # synthetic dataset's red/green/blue object classes) plus a motion
        # signature, and small seeded jitter.
        self.templates = np.tile(np.full(15, 0.2, np.float32), (n_classes, 1))
        for i in range(n_classes):
            self.templates[i, 11 + (i % 3)] += 0.6   # patch colour slot
            self.templates[i, 6 + (i % 3)] += 0.15   # motion-third signature
        self.templates += rng.normal(0, 0.01, self.templates.shape).astype(np.float32)

    def predict_proba(self, frames: np.ndarray) -> np.ndarray:
        feats = clip_features(frames)
        d = np.linalg.norm(self.templates - feats[None, :], axis=1)
        logits = -d / max(self.temperature, 1e-6)
        logits -= logits.max()
        exp = np.exp(logits)
        return (exp / exp.sum()).astype(np.float32)
