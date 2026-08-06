"""Quickstart: evaluate the built-in model against the dissertation's
perturbation battery in ~10 lines.

    python examples/quickstart.py
"""

from videorobust import (
    FrameDropout,
    GaussianBlur,
    Occlusion,
    RandomWindowPerturbation,
    RobustnessEvaluator,
    SaliencyGuidedPerturbation,
    TemplateVideoModel,
    make_dataset,
)
from videorobust.reporting import markdown_table

model = TemplateVideoModel(n_classes=3, seed=0)          # swap for your model
clips = make_dataset(n_per_class=4, seed=0)               # or load real clips

perturbations = [
    GaussianBlur(),
    Occlusion(),
    FrameDropout(),
    SaliencyGuidedPerturbation("blur"),   # targets the model-relevant region
    RandomWindowPerturbation("blur"),     # matched random baseline
]

result = RobustnessEvaluator(model, seed=0).evaluate(clips, perturbations)

print(f"Clean accuracy: {result.clean_accuracy:.2%}\n")
print(markdown_table(result.summary))

# ---------------------------------------------------------------------------
# With a real PyTorch model (e.g. Kinetics-pretrained I3D):
#
# from videorobust.adapters.torch import TorchVideoClassifierAdapter
# model = TorchVideoClassifierAdapter(i3d, preprocess=my_transform, device="cuda")
# ...same evaluator call as above.
