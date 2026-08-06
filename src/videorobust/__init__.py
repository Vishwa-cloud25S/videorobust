"""videorobust — robustness evaluation toolkit for video classifiers.

Grown out of the MSc dissertation *"Assessing the Robustness of Action
Recognition Models through Visualisation and Perturbation"* (University of
Bath, 2026): <https://github.com/Vishwa-cloud25S/action-recognition-robustness>
"""

from .evaluate import EvaluateResult, RobustnessEvaluator
from .metrics import (
    accuracy,
    accuracy_drop,
    confidence_shift,
    mean_confidence_shift,
    prediction_consistency,
)
from .models import TemplateVideoModel, VideoClassifier, clip_features
from .perturbations.base import Perturbation
from .perturbations.saliency import (
    RandomWindowPerturbation,
    SaliencyGuidedPerturbation,
    best_window,
    motion_saliency,
)
from .perturbations.spatial import GaussianBlur, Occlusion
from .perturbations.temporal import FrameDropout, FrameShuffle
from .synthetic import make_clip, make_dataset
from .video import VideoClip

__version__ = "0.1.0"

__all__ = [
    "EvaluateResult",
    "FrameDropout",
    "FrameShuffle",
    "GaussianBlur",
    "Occlusion",
    "Perturbation",
    "RandomWindowPerturbation",
    "RobustnessEvaluator",
    "SaliencyGuidedPerturbation",
    "TemplateVideoModel",
    "VideoClassifier",
    "VideoClip",
    "__version__",
    "accuracy",
    "accuracy_drop",
    "best_window",
    "clip_features",
    "confidence_shift",
    "make_clip",
    "make_dataset",
    "mean_confidence_shift",
    "motion_saliency",
    "prediction_consistency",
]
