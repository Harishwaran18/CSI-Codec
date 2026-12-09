"""Metrics, distribution-shift analysis and Pareto frontier helpers."""

from csicodec.eval.metrics import (
    bit_overhead,
    cosine_similarity,
    generalized_cosine_similarity,
    nmse_db,
    summarize,
    throughput_retained_percent,
)
from csicodec.eval.pareto import frontier_markdown, pareto_frontier, plot_pareto_frontier
from csicodec.eval.shift import (
    calibration_summary,
    evaluate_shift,
    expected_calibration_error,
    mobility_degradation,
    reliability_curve,
)

__all__ = [
    "bit_overhead",
    "calibration_summary",
    "cosine_similarity",
    "evaluate_shift",
    "expected_calibration_error",
    "frontier_markdown",
    "generalized_cosine_similarity",
    "mobility_degradation",
    "nmse_db",
    "pareto_frontier",
    "plot_pareto_frontier",
    "reliability_curve",
    "summarize",
    "throughput_retained_percent",
]
