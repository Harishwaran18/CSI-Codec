"""Unit tests for metrics, calibration and Pareto helpers."""

import numpy as np
import pytest

from csicodec.eval.metrics import (
    bit_overhead,
    cosine_similarity,
    generalized_cosine_similarity,
    nmse_db,
    summarize,
)
from csicodec.eval.pareto import frontier_markdown, pareto_frontier
from csicodec.eval.shift import expected_calibration_error, reliability_curve


def test_nmse_and_cosine_identities() -> None:
    rng = np.random.default_rng(0)
    h = rng.normal(size=(4, 2, 8, 8)) + 1j * rng.normal(size=(4, 2, 8, 8))
    assert nmse_db(h, h) == pytest.approx(-200.0, abs=1e-6) or nmse_db(h, h) < -100.0
    assert cosine_similarity(h, h) == pytest.approx(1.0, abs=1e-6)
    assert generalized_cosine_similarity(h, h) == pytest.approx(1.0, abs=1e-6)


def test_nmse_penalises_noise() -> None:
    rng = np.random.default_rng(1)
    h = rng.normal(size=(4, 2, 8, 8))
    noisy = h + 0.5 * rng.normal(size=h.shape)
    assert nmse_db(h, noisy) > nmse_db(h, h)
    assert cosine_similarity(h, noisy) < 1.0


def test_bit_overhead_and_summary() -> None:
    assert bit_overhead(64.0, 640.0) == pytest.approx(10.0)
    with pytest.raises(ValueError):
        bit_overhead(0.0, 10.0)
    summary = summarize(np.ones((2, 2, 4, 4)), np.ones((2, 2, 4, 4)))
    assert set(summary) == {"nmse_db", "cosine", "gcs"}


def test_pareto_frontier_removes_dominated_points() -> None:
    points = [
        {"name": "a", "bits_per_report": 64.0, "throughput_retained_percent": 80.0},
        {"name": "b", "bits_per_report": 128.0, "throughput_retained_percent": 95.0},
        {"name": "c", "bits_per_report": 256.0, "throughput_retained_percent": 90.0},
    ]
    frontier = pareto_frontier(points)
    assert [point["name"] for point in frontier] == ["a", "b"]
    assert "| a |" in frontier_markdown(frontier)


def test_expected_calibration_error_bounds() -> None:
    confidence = np.array([0.1, 0.2, 0.8, 0.9])
    perfect = np.array([0.0, 0.0, 1.0, 1.0])
    wrong = np.array([1.0, 1.0, 0.0, 0.0])
    assert expected_calibration_error(confidence, perfect) < 0.2
    assert expected_calibration_error(confidence, wrong) > 0.5
    curve = reliability_curve(confidence, perfect, n_bins=5)
    assert len(curve["bin_centers"]) == 5
    assert sum(curve["counts"]) == 4
