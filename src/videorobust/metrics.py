"""Robustness metrics.

Definitions follow common practice in corruption-robustness work and the
dissertation this package accompanies:

* **accuracy** — fraction of clips whose top-1 prediction matches the label.
* **accuracy drop** — clean accuracy minus perturbed accuracy (percentage
  points).
* **prediction consistency** — fraction of clips whose top-1 prediction is
  unchanged by the corruption (label-free: measures stability, not just
  correctness).
* **confidence shift** — mean change in the probability assigned to the clip's
  *clean* predicted class: ``clean_conf - perturbed_conf`` (positive = the
  model became less confident in its original answer).
"""

from __future__ import annotations

import numpy as np


def top1(probs: np.ndarray) -> np.ndarray:
    """Argmax over the last axis."""
    return np.argmax(np.asarray(probs), axis=-1)


def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    if y_true.size == 0:
        raise ValueError("empty label array")
    return float((y_true == y_pred).mean())


def accuracy_drop(clean_acc: float, perturbed_acc: float) -> float:
    return float(clean_acc - perturbed_acc)


def prediction_consistency(clean_preds: np.ndarray, perturbed_preds: np.ndarray) -> float:
    clean_preds, perturbed_preds = np.asarray(clean_preds), np.asarray(perturbed_preds)
    if clean_preds.size == 0:
        raise ValueError("empty prediction array")
    return float((clean_preds == perturbed_preds).mean())


def confidence_shift(clean_probs: np.ndarray, perturbed_probs: np.ndarray) -> np.ndarray:
    """Per-clip shift on the clean top-1 class (positive = confidence lost)."""
    clean_probs, perturbed_probs = np.asarray(clean_probs), np.asarray(perturbed_probs)
    clean_top = top1(clean_probs)
    rows = np.arange(clean_probs.shape[0])
    return clean_probs[rows, clean_top] - perturbed_probs[rows, clean_top]


def mean_confidence_shift(clean_probs: np.ndarray, perturbed_probs: np.ndarray) -> float:
    return float(confidence_shift(clean_probs, perturbed_probs).mean())
