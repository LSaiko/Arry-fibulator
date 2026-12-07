"""CPU-only tests on synthetic signals: no MIT-BIH download, no weights, no GPU."""
import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest

import detector
from debounce_sweep import debounce, runs
from ecg_dataset import ecg_to_spectrogram
from patient_calibration import rr_variability
from train import DS1, DS2, make_balanced_sampler


def test_inter_patient_split_has_no_overlap():
    assert DS1 and DS2 and not set(DS1) & set(DS2)


def test_debounce_requires_k_of_trailing_m():
    a = np.array([0, 1, 0, 1, 1, 0, 0, 0, 0], bool)
    out = debounce(a, k=2, m=4)
    assert out.tolist() == [False, False, False, True, True, True, True, False, False]
    assert debounce(a, k=1, m=1).tolist() == a.tolist()  # m == 1 shortcut


def test_runs_yields_contiguous_true_spans():
    active = np.array([0, 1, 1, 0, 0, 1, 0, 1, 1, 1], bool)
    assert list(runs(active)) == [(1, 3), (5, 6), (7, 10)]
    assert list(runs(np.zeros(5, bool))) == []


def test_robust_center_scale_resists_contamination_and_floors_scale():
    x = np.concatenate([np.random.RandomState(0).normal(10, 1, 200), [40.0] * 5])[:, None]
    med, scale = detector.robust_center_scale(x)
    assert med[0] == pytest.approx(10, abs=0.5)
    assert x.std() > 4 and scale[0] < 2  # MAD scale ignores the outliers a plain std absorbs
    flat = np.ones((50, 1))
    assert detector.robust_center_scale(flat)[1][0] > 0  # no divide-by-zero later


def test_sample_entropy_higher_for_random_than_regular_rr():
    rng = np.random.RandomState(1)
    regular = np.tile([0.8, 0.82], 6)
    irregular = rng.uniform(0.4, 1.2, 12)
    assert detector._sampen_window(irregular) > detector._sampen_window(regular)
    assert detector._sampen_window([0.8, 0.8]) == 0.0  # too short
    assert detector.rr_sampen(irregular).shape == (12,)


def test_alternation_flags_bigeminy_not_smooth_variation():
    bigeminy = np.tile([0.5, 1.1], 10)
    smooth = 0.8 + 0.05 * np.sin(np.arange(20) / 3.0)  # benign slow variation
    assert detector.rr_alternation(bigeminy)[-1] > 0.9
    assert detector.rr_alternation(smooth)[-1] < 0.0


def test_rr_variability_shape_and_zero_for_constant_rr():
    prr = np.full(20, 0.8)
    feats = rr_variability(prr, prr, 0.8)
    assert feats.shape == (20, 3) and np.allclose(feats, 0.0)
    jitter = rr_variability(prr + np.tile([0.1, -0.1], 10), prr, 0.8)
    assert jitter[-1, 0] > 0


def test_spectrogram_image_is_224_grayscale_uint8():
    t = np.arange(3600) / 360.0
    img = ecg_to_spectrogram(np.sin(2 * np.pi * 1.2 * t))
    arr = np.asarray(img)
    assert img.size == (224, 224) and arr.dtype == np.uint8 and arr.max() > arr.min()


def test_balanced_sampler_upweights_minority_class():
    labels = np.array([0] * 90 + [1] * 10)
    w = np.asarray(make_balanced_sampler(labels).weights)
    assert w[labels == 1].mean() > w[labels == 0].mean()
