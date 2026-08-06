"""Command-line interface.

    videorobust demo [--out DIR]            run the synthetic demo experiment
    videorobust evaluate --config CFG.yaml  run a YAML-configured experiment
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .evaluate import RobustnessEvaluator
from .metrics import prediction_consistency  # noqa: F401  (re-export for scripts)
from .models import TemplateVideoModel
from .perturbations.saliency import RandomWindowPerturbation, SaliencyGuidedPerturbation
from .perturbations.spatial import GaussianBlur, Occlusion
from .perturbations.temporal import FrameDropout, FrameShuffle
from .reporting import markdown_table, write_csv, write_summary_markdown
from .synthetic import make_dataset

PERTURBATION_REGISTRY = {
    "gaussian_blur": GaussianBlur,
    "occlusion": Occlusion,
    "frame_dropout": FrameDropout,
    "frame_shuffle": FrameShuffle,
    "saliency_blur": lambda: SaliencyGuidedPerturbation("blur"),
    "saliency_occlusion": lambda: SaliencyGuidedPerturbation("occlusion"),
    "random_blur": lambda: RandomWindowPerturbation("blur"),
    "random_occlusion": lambda: RandomWindowPerturbation("occlusion"),
}


def _default_stack():
    """The dissertation's perturbation stack, incl. localised-vs-random pairs."""
    return [
        GaussianBlur(),
        Occlusion(),
        FrameDropout(),
        FrameShuffle(),
        SaliencyGuidedPerturbation("blur"),
        RandomWindowPerturbation("blur"),
        SaliencyGuidedPerturbation("occlusion"),
        RandomWindowPerturbation("occlusion"),
    ]


def _run_and_report(model, clips, perturbations, out_dir: Path, seed: int) -> None:
    evaluator = RobustnessEvaluator(model, seed=seed)
    result = evaluator.evaluate(clips, perturbations)

    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(out_dir / "results.csv", result.rows)
    write_csv(out_dir / "summary.csv", result.summary)
    write_summary_markdown(
        out_dir / "summary.md", result.summary, clean_accuracy=result.clean_accuracy
    )

    print(f"\nModel: {getattr(model, 'name', model)}  |  clips: {len(clips)}")
    if result.clean_accuracy is not None:
        print(f"Clean accuracy: {result.clean_accuracy:.2%}\n")
    print(markdown_table(result.summary))
    print(f"\nWrote: {out_dir/'results.csv'}, {out_dir/'summary.csv'}, {out_dir/'summary.md'}")


def cmd_demo(args: argparse.Namespace) -> int:
    model = TemplateVideoModel(n_classes=3, seed=args.model_seed)
    clips = make_dataset(n_per_class=args.n_per_class, seed=args.seed)
    _run_and_report(model, clips, _default_stack(), Path(args.out), args.seed)
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    import yaml

    cfg = yaml.safe_load(Path(args.config).read_text())
    seed = int(cfg.get("seed", 0))

    mcfg = cfg.get("model", {"type": "template", "n_classes": 3})
    if mcfg.get("type", "template") != "template":
        raise SystemExit(
            f"Unknown model type {mcfg.get('type')!r}. "
            "For real models, use videorobust as a library (see examples/)."
        )
    model = TemplateVideoModel(
        n_classes=int(mcfg.get("n_classes", 3)),
        seed=int(mcfg.get("seed", 0)),
        temperature=float(mcfg.get("temperature", 0.5)),
    )

    dcfg = cfg.get("dataset", {"type": "synthetic"})
    if dcfg.get("type", "synthetic") != "synthetic":
        raise SystemExit("Only the built-in 'synthetic' dataset is bundled.")
    clips = make_dataset(
        n_per_class=int(dcfg.get("n_per_class", 4)),
        n_classes=int(dcfg.get("n_classes", mcfg.get("n_classes", 3))),
        seed=seed,
    )

    perturbations, grids = [], {}
    for entry in cfg.get("perturbations", [{"name": n} for n in PERTURBATION_REGISTRY]):
        name = entry["name"] if isinstance(entry, dict) else str(entry)
        if name not in PERTURBATION_REGISTRY:
            raise SystemExit(
                f"Unknown perturbation {name!r}. "
                f"Available: {sorted(PERTURBATION_REGISTRY)}"
            )
        pert = PERTURBATION_REGISTRY[name]()
        perturbations.append(pert)
        if isinstance(entry, dict) and "intensities" in entry:
            grids[pert.name] = [float(v) for v in entry["intensities"]]

    evaluator = RobustnessEvaluator(model, seed=seed)
    result = evaluator.evaluate(clips, perturbations, intensities=grids)
    out_dir = Path(cfg.get("output", {}).get("dir", "videorobust_results"))
    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(out_dir / "results.csv", result.rows)
    write_csv(out_dir / "summary.csv", result.summary)
    write_summary_markdown(
        out_dir / "summary.md", result.summary, clean_accuracy=result.clean_accuracy
    )
    print(markdown_table(result.summary))
    print(f"\nWrote results to {out_dir}/")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="videorobust",
        description="Robustness evaluation toolkit for video classifiers.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="run the synthetic demo experiment")
    p_demo.add_argument("--out", default="videorobust_results")
    p_demo.add_argument("--n-per-class", type=int, default=4)
    p_demo.add_argument("--seed", type=int, default=0)
    p_demo.add_argument("--model-seed", type=int, default=0)
    p_demo.set_defaults(func=cmd_demo)

    p_eval = sub.add_parser("evaluate", help="run a YAML-configured experiment")
    p_eval.add_argument("--config", required=True)
    p_eval.set_defaults(func=cmd_evaluate)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
