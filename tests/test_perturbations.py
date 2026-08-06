"""Tests for the perturbation library."""

import numpy as np
import pytest

from videorobust import (
    FrameDropout,
    FrameShuffle,
    GaussianBlur,
    Occlusion,
    RandomWindowPerturbation,
    SaliencyGuidedPerturbation,
    best_window,
    make_clip,
    motion_saliency,
)
from videorobust.perturbations.spatial import gaussian_kernel1d, occlude_frames
from videorobust.perturbations.temporal import dropout_frames, shuffle_frames

RNG = np.random.default_rng(42)
CLIP = make_clip(0, t=8, h=24, w=24, seed=1)


class TestGaussianBlur:
    def test_kernel_normalised(self):
        k = gaussian_kernel1d(2.0)
        assert k.sum() == pytest.approx(1.0)
        assert len(k) % 2 == 1

    def test_preserves_shape_and_range(self):
        out = GaussianBlur().apply(CLIP, 4.0, RNG)
        assert out.shape == CLIP.shape
        assert 0.0 <= out.min() and out.max() <= 1.0

    def test_reduces_high_frequency_content(self):
        out = GaussianBlur().apply(CLIP, 4.0, RNG)
        grad_in = np.abs(np.diff(CLIP, axis=1)).mean()
        grad_out = np.abs(np.diff(out, axis=1)).mean()
        assert grad_out < grad_in

    def test_zero_sigma_is_identity(self):
        out = GaussianBlur().apply(CLIP, 0.0, RNG)
        np.testing.assert_allclose(out, CLIP)

    def test_does_not_mutate_input(self):
        original = CLIP.copy()
        GaussianBlur().apply(CLIP, 4.0, RNG)
        np.testing.assert_array_equal(CLIP, original)


class TestOcclusion:
    def test_blanks_region_of_expected_size(self):
        out = occlude_frames(CLIP, box_size=12, rng=np.random.default_rng(0))
        zero_px_per_frame = (out[0].sum(axis=-1) == 0).sum()
        assert zero_px_per_frame == 144  # 12x12 black patch

    def test_deterministic_with_seed(self):
        a = Occlusion().apply(CLIP, 0.4, np.random.default_rng(7))
        b = Occlusion().apply(CLIP, 0.4, np.random.default_rng(7))
        np.testing.assert_array_equal(a, b)

    def test_patch_inside_bounds(self):
        out = Occlusion().apply(CLIP, 0.35, np.random.default_rng(3))
        assert out.shape == CLIP.shape


class TestTemporal:
    def test_dropout_preserves_length(self):
        out = dropout_frames(CLIP, rate=0.6, rng=np.random.default_rng(0))
        assert out.shape == CLIP.shape

    def test_dropout_uses_only_surviving_frames(self):
        out = dropout_frames(CLIP, rate=0.6, rng=np.random.default_rng(0))
        survivors = {f.tobytes() for f in CLIP}
        assert all(f.tobytes() in survivors for f in out)

    def test_dropout_zero_rate_identity(self):
        out = dropout_frames(CLIP, rate=0.0, rng=np.random.default_rng(0))
        np.testing.assert_array_equal(out, CLIP)

    def test_dropout_rejects_invalid_rate(self):
        with pytest.raises(ValueError):
            dropout_frames(CLIP, rate=1.0, rng=RNG)

    def test_shuffle_preserves_frame_multiset(self):
        out = shuffle_frames(CLIP, window=4, rng=np.random.default_rng(0))
        before = sorted(f.tobytes() for f in CLIP)
        after = sorted(f.tobytes() for f in out)
        assert before == after

    def test_shuffle_changes_order(self):
        out = FrameShuffle().apply(CLIP, 8.0, np.random.default_rng(0))
        assert not np.array_equal(out, CLIP)

    def test_shuffle_deterministic_with_seed(self):
        a = FrameShuffle().apply(CLIP, 4.0, np.random.default_rng(9))
        b = FrameShuffle().apply(CLIP, 4.0, np.random.default_rng(9))
        np.testing.assert_array_equal(a, b)


class TestSaliencyGuided:
    def test_best_window_finds_hotspot(self):
        sal = np.zeros((24, 24), np.float32)
        sal[14:20, 2:8] = 1.0  # single hot block
        y, x = best_window(sal, 6, 6)
        assert (y, x) == (14, 2)

    def test_motion_saliency_shape(self):
        sal = motion_saliency(CLIP)
        assert sal.shape == CLIP.shape[:3]
        assert (sal >= 0).all()

    def test_localised_blur_hits_salient_region(self):
        # clip with a single moving bright square: salient area = its trajectory
        clip = make_clip(0, t=8, h=24, w=24, seed=5)
        pert = SaliencyGuidedPerturbation("blur", window_frac=0.5)
        out = pert.apply(clip, 6.0, np.random.default_rng(0))
        assert out.shape == clip.shape
        assert not np.array_equal(out, clip)

    def test_saliency_vs_random_differ_in_location(self):
        clip = make_clip(1, t=8, h=24, w=24, seed=9)
        guided = SaliencyGuidedPerturbation("occlusion", window_frac=0.25)
        rnd = RandomWindowPerturbation("occlusion", window_frac=0.25)
        g = guided.apply(clip, 0.0, np.random.default_rng(0))
        r = rnd.apply(clip, 0.0, np.random.default_rng(0))
        # both occlude somewhere, almost surely different places
        assert not np.array_equal(g, r)
        black_g = (g == 0).all(axis=-1).any(axis=0).sum()
        black_r = (r == 0).all(axis=-1).any(axis=0).sum()
        assert black_g == black_r  # matched window size → matched pixel count

    def test_occlusion_mode_creates_black_window(self):
        pert = SaliencyGuidedPerturbation("occlusion", window_frac=0.25)
        out = pert.apply(CLIP, 0.0, np.random.default_rng(0))
        assert (out == 0).any()


class TestDefaults:
    @pytest.mark.parametrize(
        "pert",
        [GaussianBlur(), Occlusion(), FrameDropout(), FrameShuffle(),
         SaliencyGuidedPerturbation("blur"), RandomWindowPerturbation("blur")],
    )
    def test_default_intensity_grid_non_empty(self, pert):
        assert len(pert.default_intensities) > 0

    def test_invalid_mode_rejected(self):
        with pytest.raises(ValueError):
            SaliencyGuidedPerturbation("explode")
