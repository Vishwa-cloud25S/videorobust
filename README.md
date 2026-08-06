# videorobust

![CI](https://github.com/Vishwa-cloud25S/videorobust/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.10--3.13-blue)
![License](https://img.shields.io/badge/license-MIT-green)

**Robustness evaluation toolkit for video classifiers** — perturbation library,
saliency-guided (localised) attacks, stability metrics and a deterministic
experiment harness. Framework-agnostic: wrap any PyTorch/Keras/ONNX video
model, run a corruption battery, get reproducible result tables.

This package generalises the experimental core of my MSc dissertation
(*Assessing the Robustness of Action Recognition Models through Visualisation
and Perturbation*, University of Bath — [dissertation repo & PDF](https://github.com/Vishwa-cloud25S/action-recognition-robustness))
into a reusable, tested library. The dissertation's central finding — that
corrupting the regions a model *relies on* (per Grad-CAM) is far more
damaging than corrupting random regions — is encoded here as a first-class
paired experiment: `SaliencyGuidedPerturbation` vs. `RandomWindowPerturbation`.

## Install

```bash
pip install -e .            # core (numpy only)
pip install -e ".[torch]"   # + PyTorch adapter
pip install -e ".[dev]"     # + pytest, ruff
```

## Quickstart

```python
from videorobust import (
    RobustnessEvaluator, TemplateVideoModel, make_dataset,
    GaussianBlur, Occlusion, FrameDropout,
    SaliencyGuidedPerturbation, RandomWindowPerturbation,
)

model = TemplateVideoModel(n_classes=3, seed=0)      # ← swap in your model
clips = make_dataset(n_per_class=4, seed=0)          # ← or load real clips

stack = [GaussianBlur(), Occlusion(), FrameDropout(),
         SaliencyGuidedPerturbation("occlusion"),    # targets salient window
         RandomWindowPerturbation("occlusion")]      # matched random baseline

result = RobustnessEvaluator(model, seed=0).evaluate(clips, stack)
```

```python
from videorobust.reporting import markdown_table
print(markdown_table(result.summary))
```

With a real PyTorch model (e.g. Kinetics-pretrained I3D, as in the dissertation):

```python
from videorobust.adapters.torch import TorchVideoClassifierAdapter
model = TorchVideoClassifierAdapter(i3d, preprocess=my_transform, device="cuda")
```

## CLI

```bash
videorobust demo                                        # synthetic benchmark (~2 s)
videorobust evaluate --config configs/example_experiment.yaml
```

## What you get

Output of `videorobust demo` on the bundled synthetic dataset (12 clips, 3
classes, deterministic demo model — CPU only, no downloads):

| perturbation | kind | intensity | prediction_consistency | mean_conf_shift | accuracy_drop |
|---|---|---|---|---|---|
| frame_dropout | temporal | 0.8 | 0.8333 | 0.0361 | 0.1667 |
| gaussian_blur | spatial | 4.0 | 1.0 | 0.2517 | 0.0 |
| occlusion | spatial | 0.35 | 1.0 | 0.0018 | 0.0 |
| random_occlusion | localised | 8.0 | 0.9167 | 0.0174 | 0.0833 |
| **saliency_occlusion** | **localised** | **8.0** | **0.6667** | **0.0692** | **0.3333** |

The synthetic dataset is designed so the class signal lives in a small moving
object — which makes the dissertation's phenomenon directly observable:

* **localised ≫ random** — occluding the salient window drops consistency to
  0.67 while equally-sized random windows barely move it (1.0 → 0.92);
* **dose–response** — confidence shift grows monotonically with blur σ;
* **temporal tolerance** — predictions survive heavy frame dropout/shuffling
  until ~80 % of frames are destroyed.

Full per-clip rows are written to `results.csv`, grouped metrics to
`summary.csv`, and a README-ready table to `summary.md`.

## Concepts

| Piece | What it does |
|---|---|
| `VideoClip` | `(T, H, W, C)` float container with validation |
| `Perturbation` | Spatial (Gaussian blur, occlusion), temporal (frame dropout, shuffle), **localised** (saliency-guided + random-window baseline) |
| `RobustnessEvaluator` | Runs clips × perturbations × intensities, deterministic sub-seeding per trial |
| Metrics | accuracy drop, prediction consistency, confidence shift on clean-predicted class |
| `adapters.torch` | Wrap any `nn.Module` video model |
| `synthetic` | Zero-dependency dataset generator for demos/tests/CI |

## Reproducing dissertation experiments

The dissertation's localised-vs-random comparison on UCF101 (I3D + Grad-CAM)
maps directly onto this API:

```python
SaliencyGuidedPerturbation("blur", saliency_fn=my_gradcam_fn, window_frac=0.3)
```

where `my_gradcam_fn(frames) -> (T, H, W)` returns per-frame Grad-CAM maps
(averaged over time to select the window). See the
[dissertation repo](https://github.com/Vishwa-cloud25S/action-recognition-robustness)
for the full research context, results and write-up.

## Repository layout

```
src/videorobust/
  video.py                  # VideoClip container
  perturbations/            # spatial, temporal, saliency-guided
  models.py                 # adapter protocol + deterministic demo model
  synthetic.py              # demo/test dataset generator
  evaluate.py               # experiment harness
  metrics.py                # accuracy drop, consistency, confidence shift
  reporting.py              # CSV + Markdown writers
  cli.py                    # `videorobust demo|evaluate`
  adapters/torch.py         # optional PyTorch adapter
configs/example_experiment.yaml
examples/quickstart.py
tests/                      # 48 tests, CPU-only
```

## Roadmap

* Video Compression/codec corruptions (H.264 quantisation, packet-loss jitter)
* Common-corruptions benchmark suite aligned with Hendrycks & Dietterich
* More saliency bridges (attention rollout for TimeSformer/VideoMAE)
* Optional pandas/Polars result frames + plotting helpers

## Citation

If you use this toolkit, please cite the underlying works:

* Carreira & Zisserman (2017), *Quo Vadis, Action Recognition?*, CVPR.
* Selvaraju et al. (2020), *Grad-CAM*, IJCV 128(2).
* Soomro et al. (2012), *UCF101*, arXiv:1212.0402.
* Odduri, V. (2026), *Assessing the Robustness of Action Recognition Models
  through Visualisation and Perturbation*, MSc dissertation, University of Bath.

## License

MIT — see [LICENSE](LICENSE).
