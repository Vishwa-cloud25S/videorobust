"""Tests for metrics and the evaluation harness."""

import numpy as np
import pytest

from videorobust import (
    GaussianBlur,
    Occlusion,
    RobustnessEvaluator,
    SaliencyGuidedPerturbation,
    TemplateVideoModel,
    VideoClip,
    accuracy,
    accuracy_drop,
    confidence_shift,
    make_dataset,
    mean_confidence_shift,
    prediction_consistency,
)


class TestMetrics:
    def test_accuracy(self):
        assert accuracy(np.array([0, 1, 2]), np.array([0, 1, 1])) == pytest.approx(2 / 3)

    def test_accuracy_empty_rejected(self):
        with pytest.raises(ValueError):
            accuracy(np.array([]), np.array([]))

    def test_accuracy_drop(self):
        assert accuracy_drop(0.9, 0.4) == pytest.approx(0.5)

    def test_prediction_consistency(self):
        assert prediction_consistency(np.array([1, 1, 2]), np.array([1, 2, 2])) == pytest.approx(2 / 3)

    def test_confidence_shift_per_clip(self):
        clean = np.array([[0.8, 0.2], [0.3, 0.7]], np.float32)
        pert = np.array([[0.5, 0.5], [0.6, 0.4]], np.float32)
        shift = confidence_shift(clean, pert)
        # shift measured on the *clean top-1* class: class0 for row0, class1 row1
        np.testing.assert_allclose(shift, [0.3, 0.3], rtol=1e-6)

    def test_mean_confidence_shift(self):
        clean = np.array([[0.8, 0.2]], np.float32)
        pert = np.array([[0.8, 0.2]], np.float32)
        assert mean_confidence_shift(clean, pert) == pytest.approx(0.0)


class TestTemplateModel:
    def test_probs_sum_to_one(self):
        clips = make_dataset(n_per_class=2, seed=0)
        model = TemplateVideoModel(n_classes=3, seed=0)
        for c in clips:
            p = model.predict_proba(c.frames)
            assert p.shape == (3,)
            assert p.sum() == pytest.approx(1.0, abs=1e-5)

    def test_deterministic(self):
        clips = make_dataset(n_per_class=2, seed=0)
        model = TemplateVideoModel(n_classes=3, seed=0)
        np.testing.assert_array_equal(
            model.predict_proba(clips[0].frames), model.predict_proba(clips[0].frames)
        )

    def test_recovers_synthetic_classes(self):
        # the hand-crafted features should separate the synthetic classes
        clips = make_dataset(n_per_class=4, seed=0)
        model = TemplateVideoModel(n_classes=3, seed=0)
        preds = [int(model.predict_proba(c.frames).argmax()) for c in clips]
        assert len(set(preds)) == 3  # uses all three classes


class TestEvaluator:
    def setup_method(self):
        self.clips = make_dataset(n_per_class=2, seed=0)
        self.model = TemplateVideoModel(n_classes=3, seed=0)

    def test_rows_cover_full_grid(self):
        ev = RobustnessEvaluator(self.model, seed=0)
        perts = [GaussianBlur(), Occlusion()]
        grids = {"gaussian_blur": [2.0, 4.0], "occlusion": [0.25]}
        res = ev.evaluate(self.clips, perts, intensities=grids)
        # 6 clips × (2 blur intensities + 1 occlusion intensity)
        assert len(res.rows) == 6 * 3
        assert len(res.summary) == 3  # one row per (perturbation, intensity)

    def test_perfect_model_consistency_at_mild_corruption(self):
        ev = RobustnessEvaluator(self.model, seed=0)
        res = ev.evaluate(self.clips, [GaussianBlur()], intensities={"gaussian_blur": [0.5]})
        consistency = [r["consistent"] for r in res.rows]
        assert sum(consistency) >= len(consistency) * 0.8  # mostly stable at mild blur

    def test_summary_keys(self):
        ev = RobustnessEvaluator(self.model, seed=0)
        res = ev.evaluate(self.clips, [GaussianBlur()], intensities={"gaussian_blur": [2.0]})
        row = res.summary[0]
        for key in ("perturbation", "kind", "intensity", "n_clips",
                    "prediction_consistency", "mean_conf_shift", "accuracy",
                    "accuracy_drop"):
            assert key in row

    def test_deterministic_end_to_end(self):
        a = RobustnessEvaluator(self.model, seed=7).evaluate(self.clips, [Occlusion()])
        b = RobustnessEvaluator(self.model, seed=7).evaluate(self.clips, [Occlusion()])
        assert a.rows == b.rows

    def test_missing_labels_handled(self):
        clips = [VideoClip(frames=c.frames, name=f"nolab{i}") for i, c in enumerate(self.clips)]
        ev = RobustnessEvaluator(self.model, seed=0)
        res = ev.evaluate(clips, [GaussianBlur()], intensities={"gaussian_blur": [2.0]})
        assert res.clean_accuracy is None
        assert all(r["correct"] is None for r in res.rows)

    def test_saliency_guided_hurts_more_than_mild_blur(self):
        """The dissertation's headline pattern, reproduced on the synthetic set:
        targeting salient regions degrades consistency more than global blur of
        comparable 'mild' intensity."""
        ev = RobustnessEvaluator(self.model, seed=0)
        res_mild = ev.evaluate(self.clips, [GaussianBlur()], intensities={"gaussian_blur": [1.0]})
        res_guided = ev.evaluate(
            self.clips, [SaliencyGuidedPerturbation("occlusion")], intensities={"saliency_occlusion": [1.0]}
        )
        cons_mild = np.mean([r["consistent"] for r in res_mild.rows])
        cons_guided = np.mean([r["consistent"] for r in res_guided.rows])
        assert cons_guided <= cons_mild
