"""Experiment harness: run a model over clips × perturbations × intensities
and collect per-trial rows plus an aggregated summary.

The harness is deliberately simple and framework-agnostic — deterministic
given a seed, dependency-free, and directly consumable by pandas/CSV.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .metrics import accuracy as _accuracy
from .perturbations.base import Perturbation
from .video import VideoClip


@dataclass
class EvaluateResult:
    """Rows (one per clip × perturbation × intensity) + grouped summary."""

    rows: list[dict] = field(default_factory=list)
    summary: list[dict] = field(default_factory=list)
    clean_accuracy: float | None = None

    def to_csv_rows(self) -> list[dict]:
        return self.rows


class RobustnessEvaluator:
    """Run robustness experiments for a :class:`~videorobust.models.VideoClassifier`.

    Parameters
    ----------
    model:
        Object with ``predict_proba(frames) -> (n_classes,)``.
    seed:
        Base seed — every (clip, perturbation, intensity) trial gets a
        deterministic sub-seed, so runs are exactly reproducible.
    """

    def __init__(self, model, seed: int = 0):
        self.model = model
        self.seed = int(seed)

    # ------------------------------------------------------------------
    def evaluate(
        self,
        clips: list[VideoClip],
        perturbations: list[Perturbation],
        intensities: dict[str, list[float]] | None = None,
    ) -> EvaluateResult:
        intensities = intensities or {}
        result = EvaluateResult()

        clean_probs = [self.model.predict_proba(c.frames) for c in clips]
        clean_preds = [int(p.argmax()) for p in clean_probs]
        labels = [c.label for c in clips]
        if all(lab is not None for lab in labels):
            result.clean_accuracy = _accuracy(
                np.asarray(labels), np.asarray(clean_preds)
            )

        for ci, clip in enumerate(clips):
            clean_p = np.asarray(clean_probs[ci])
            clean_pred = clean_preds[ci]
            for pj, pert in enumerate(perturbations):
                grid = intensities.get(pert.name, list(pert.default_intensities))
                for ik, inten in enumerate(grid):
                    rng = np.random.default_rng(
                        np.random.SeedSequence([self.seed, ci, pj, ik])
                    )
                    perturbed = pert.apply(clip.frames, float(inten), rng)
                    pert_p = np.asarray(self.model.predict_proba(perturbed))
                    pert_pred = int(pert_p.argmax())
                    result.rows.append(
                        {
                            "clip": clip.name or f"clip_{ci}",
                            "label": clip.label,
                            "model": getattr(self.model, "name", type(self.model).__name__),
                            "perturbation": pert.name,
                            "kind": pert.kind,
                            "intensity": float(inten),
                            "clean_pred": clean_pred,
                            "pert_pred": pert_pred,
                            "consistent": bool(clean_pred == pert_pred),
                            "correct": bool(pert_pred == clip.label)
                            if clip.label is not None
                            else None,
                            "clean_conf": float(clean_p[clean_pred]),
                            "pert_conf_on_clean": float(pert_p[clean_pred]),
                            "conf_shift": float(clean_p[clean_pred] - pert_p[clean_pred]),
                        }
                    )

        result.summary = self._summarize(result.rows, result.clean_accuracy)
        return result

    # ------------------------------------------------------------------
    @staticmethod
    def _summarize(rows: list[dict], clean_acc: float | None) -> list[dict]:
        groups: dict[tuple, list[dict]] = {}
        for r in rows:
            groups.setdefault((r["perturbation"], r["kind"], r["intensity"]), []).append(r)

        summary: list[dict] = []
        for (name, kind, inten), rs in sorted(groups.items()):
            n = len(rs)
            consistency = sum(r["consistent"] for r in rs) / n
            entry = {
                "perturbation": name,
                "kind": kind,
                "intensity": inten,
                "n_clips": n,
                "prediction_consistency": round(consistency, 4),
                "mean_conf_shift": round(float(np.mean([r["conf_shift"] for r in rs])), 4),
                "mean_clean_conf": round(float(np.mean([r["clean_conf"] for r in rs])), 4),
            }
            if clean_acc is not None and all(r["correct"] is not None for r in rs):
                pert_acc = sum(r["correct"] for r in rs) / n
                entry["accuracy"] = round(pert_acc, 4)
                entry["accuracy_drop"] = round(clean_acc - pert_acc, 4)
            summary.append(entry)
        return summary
