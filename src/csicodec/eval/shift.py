"""Distribution-shift, mobility and calibration analysis (3GPP TR 38.843)."""

from __future__ import annotations

from typing import Any

import numpy as np

from csicodec.data.preprocessing import destandardize, ri_to_complex, standardize, standardize_with
from csicodec.eval.metrics import cosine_similarity, nmse_db
from csicodec.sim.downlink import LinkConfig, evaluate_downlink_link, required_sinr_db


def expected_calibration_error(
    confidences: np.ndarray, accuracies: np.ndarray, n_bins: int = 10
) -> float:
    """Expected calibration error over ``n_bins`` equal-width confidence bins."""
    confidence = np.asarray(confidences, dtype=np.float64).ravel()
    accuracy = np.asarray(accuracies, dtype=np.float64).ravel()
    if confidence.shape != accuracy.shape:
        raise ValueError("confidences and accuracies must have the same shape.")
    if confidence.size == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    indices = np.clip(np.digitize(confidence, edges[1:-1]), 0, n_bins - 1)
    error = 0.0
    for bin_index in range(n_bins):
        mask = indices == bin_index
        if not np.any(mask):
            continue
        error += mask.mean() * abs(accuracy[mask].mean() - confidence[mask].mean())
    return float(error)


def reliability_curve(
    confidences: np.ndarray, accuracies: np.ndarray, n_bins: int = 10
) -> dict[str, list[Any]]:
    """Binned reliability diagram data."""
    confidence = np.asarray(confidences, dtype=np.float64).ravel()
    accuracy = np.asarray(accuracies, dtype=np.float64).ravel()
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    indices = np.clip(np.digitize(confidence, edges[1:-1]), 0, n_bins - 1)
    centers, observed, predicted, counts = [], [], [], []
    for bin_index in range(n_bins):
        mask = indices == bin_index
        centers.append(float((edges[bin_index] + edges[bin_index + 1]) / 2))
        counts.append(int(mask.sum()))
        predicted.append(float(confidence[mask].mean()) if mask.any() else 0.0)
        observed.append(float(accuracy[mask].mean()) if mask.any() else 0.0)
    return {
        "bin_centers": centers,
        "predicted": predicted,
        "observed": observed,
        "counts": counts,
    }


def _normalize_with_reference(
    samples: np.ndarray, reference: np.ndarray
) -> tuple[np.ndarray, np.ndarray, dict]:
    normalized, metadata = standardize(reference)
    return normalized, standardize_with(samples, metadata), metadata


def evaluate_shift(
    codec: Any,
    bundles: dict,
    reference_split: str = "test",
    snr_db: float = 10.0,
    cqi_table: str = "64qam",
) -> dict[str, dict]:
    """Zero-shot evaluation of a codec across mobility, shift and measured-like splits.

    Normalisation statistics are taken from ``reference_split`` only, so no
    target-split information leaks into the evaluation.
    """
    if reference_split not in bundles:
        raise KeyError(f"reference_split '{reference_split}' not in bundles.")
    reference = bundles[reference_split].samples
    _, _, norm_metadata = _normalize_with_reference(reference, reference)

    results: dict[str, dict] = {}
    for name, bundle in bundles.items():
        _, samples, _ = _normalize_with_reference(bundle.samples, reference)
        samples = np.clip(samples, 0.0, 1.0)
        bitstream, bits_per_sample = codec.compress_bits(samples)
        reconstruction = np.clip(codec.decompress_bits(bitstream, shape=samples.shape), 0.0, 1.0)

        # Metrics are computed on the raw angular-delay scale: min-max mapping adds a
        # large DC offset that would otherwise dominate NMSE and cosine similarity.
        raw_true = destandardize(samples, norm_metadata)
        raw_hat = destandardize(reconstruction, norm_metadata)
        h_true = ri_to_complex(raw_true)
        h_hat = ri_to_complex(raw_hat)
        link_cfg = LinkConfig(snr_db=snr_db, cqi_table=cqi_table)
        link = evaluate_downlink_link(h_true, h_hat, cfg=link_cfg)
        perfect = evaluate_downlink_link(h_true, h_true, cfg=link_cfg)

        confidence = link.cqi / 15.0
        success = float(link.mean_sinr_db >= required_sinr_db(link.cqi, cqi_table))
        results[name] = {
            "split": bundle.split,
            "domain": bundle.domain.value,
            "velocity_kmh": bundle.velocity_kmh,
            "n_samples": bundle.n_samples,
            "bits_per_sample": bits_per_sample,
            "nmse_db": nmse_db(raw_true, raw_hat),
            "cosine": cosine_similarity(raw_true, raw_hat),
            "spectral_efficiency_bps_hz": link.spectral_efficiency_bps_hz,
            "perfect_spectral_efficiency_bps_hz": perfect.spectral_efficiency_bps_hz,
            "throughput_retained_percent": (
                100.0 * link.spectral_efficiency_bps_hz / perfect.spectral_efficiency_bps_hz
                if perfect.spectral_efficiency_bps_hz > 0
                else 0.0
            ),
            "predicted_cqi": link.cqi,
            "realized_sinr_db": link.mean_sinr_db,
            "bler_violation_rate": link.bler_violation_rate,
            "confidence": confidence,
            "success": success,
            "normalization": norm_metadata,
        }
    return results


def mobility_degradation(results: dict[str, dict], reference: str = "test") -> dict[str, float]:
    """Throughput loss (%) of each mobility split relative to ``reference``."""
    if reference not in results:
        raise KeyError(f"reference split '{reference}' missing from results.")
    base = results[reference]["throughput_retained_percent"]
    if base <= 0:
        return dict.fromkeys(results, 0.0)
    return {
        name: 100.0 * (base - value["throughput_retained_percent"]) / base
        for name, value in results.items()
    }


def calibration_summary(results: dict[str, dict], n_bins: int = 10) -> dict:
    """Reliability-diagram data and ECE over all evaluated splits."""
    confidences = np.array([value["confidence"] for value in results.values()])
    successes = np.array([value["success"] for value in results.values()])
    return {
        "ece": expected_calibration_error(confidences, successes, n_bins=n_bins),
        "curve": reliability_curve(confidences, successes, n_bins=n_bins),
    }
