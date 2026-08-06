"""Core video container used across the library.

A video is represented as a float32 array of shape (T, H, W, C) with values in
[0, 1] — the minimal common denominator between research frameworks. Adapters
for PyTorch / torchvision pipelines are provided separately (see
``videorobust.adapters.torch``) so the core stays dependency-light.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class VideoClip:
    """An in-memory video clip.

    Parameters
    ----------
    frames:
        Array of shape ``(T, H, W, C)``, dtype float32 (or convertible),
        values in ``[0, 1]``.
    fps:
        Frames per second of the source video (metadata only).
    label:
        Optional integer class label.
    name:
        Optional identifier used in result tables.
    """

    frames: np.ndarray
    fps: float = 30.0
    label: int | None = None
    name: str = ""
    metadata: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        arr = np.asarray(self.frames, dtype=np.float32)
        if arr.ndim != 4:
            raise ValueError(
                f"frames must have shape (T, H, W, C); got ndim={arr.ndim}"
            )
        if arr.shape[0] == 0:
            raise ValueError("clip has zero frames")
        if float(arr.min()) < 0.0 or float(arr.max()) > 1.0:
            raise ValueError("frames must be normalised to [0, 1]")
        self.frames = arr

    # -- convenience accessors ------------------------------------------------
    @property
    def n_frames(self) -> int:
        return self.frames.shape[0]

    @property
    def height(self) -> int:
        return self.frames.shape[1]

    @property
    def width(self) -> int:
        return self.frames.shape[2]

    @property
    def channels(self) -> int:
        return self.frames.shape[3]

    def copy(self, *, frames: np.ndarray | None = None) -> VideoClip:
        """Return a copy, optionally with replaced frames."""
        return VideoClip(
            frames=self.frames.copy() if frames is None else frames,
            fps=self.fps,
            label=self.label,
            name=self.name,
            metadata=dict(self.metadata),
        )
