"""Perturbation interface."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class Perturbation(ABC):
    """A corruption applied to a video clip.

    Subclasses implement :meth:`apply`, which receives the raw ``(T, H, W, C)``
    frames, a scalar ``intensity`` and a seeded ``numpy.random.Generator`` and
    must return a **new** frames array of the same shape (temporal
    perturbations keep ``T`` constant by resampling frames).
    """

    #: human-readable identifier used in result tables
    name: str = "perturbation"
    #: "spatial" | "temporal" | "hybrid" | "localised"
    kind: str = "spatial"
    #: intensity grid used when an experiment does not specify one
    default_intensities: tuple[float, ...] = ()

    @abstractmethod
    def apply(
        self, frames: np.ndarray, intensity: float, rng: np.random.Generator
    ) -> np.ndarray:
        """Return perturbed frames with the same shape as ``frames``."""

    def __repr__(self) -> str:  # pragma: no cover - debugging helper
        return f"{type(self).__name__}(name={self.name!r}, kind={self.kind!r})"
