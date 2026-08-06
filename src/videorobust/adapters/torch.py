"""PyTorch adapter — wrap any ``nn.Module`` video classifier.

Torch is an *optional* dependency; importing this module without torch
installed raises a helpful error. Example (wrapping a Kinetics-pretrained I3D,
as in the accompanying dissertation):

>>> from videorobust.adapters.torch import TorchVideoClassifierAdapter
>>> adapter = TorchVideoClassifierAdapter(i3d_model, device="cuda",
...                                       preprocess=my_resize_normalise)
>>> evaluator = RobustnessEvaluator(adapter)
"""

from __future__ import annotations

import numpy as np


def _require_torch():
    try:
        import torch
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "PyTorch is required for TorchVideoClassifierAdapter. "
            "Install it with: pip install torch  (or install the extra: "
            "pip install 'videorobust[torch]')"
        ) from exc
    return torch


class TorchVideoClassifierAdapter:
    """Adapt a PyTorch video model to the videorobust contract.

    Parameters
    ----------
    model:
        ``nn.Module`` whose forward accepts ``(1, C, T, H, W)`` and returns
        logits ``(1, n_classes)``.
    preprocess:
        Optional callable applied to the NumPy frames before tensorisation
        (resize / normalise / centre-crop, ...).
    device:
        Torch device string.
    name:
        Label written into result tables.
    """

    def __init__(self, model, preprocess=None, device: str = "cpu",
                 name: str = "torch-model"):
        self._torch = _require_torch()
        self.model = model.to(device).eval()
        self.preprocess = preprocess
        self.device = device
        self.name = name

    def predict_proba(self, frames: np.ndarray) -> np.ndarray:
        torch = self._torch
        if self.preprocess is not None:
            frames = self.preprocess(frames)
        # (T, H, W, C) -> (1, C, T, H, W)
        x = torch.from_numpy(np.ascontiguousarray(frames)).permute(3, 0, 1, 2)
        x = x.unsqueeze(0).float().to(self.device)
        with torch.no_grad():
            logits = self.model(x)
            if isinstance(logits, (tuple, list)):  # some I3D heads return tuples
                logits = logits[0]
            probs = torch.softmax(logits, dim=-1)
        return probs.squeeze(0).cpu().numpy().astype(np.float32)
