"""Evaluation metrics: NMSE, generalized cosine similarity and overhead."""

from __future__ import annotations

import numpy as np


def _as_complex(samples: np.ndarray) -> np.ndarray:
    x = np.asarray(samples)
    if x.ndim >= 2 and x.shape[1] == 2 and not np.iscomplexobj(x):
        return (x[:, 0] + 1j * x[:, 1]).astype(np.complex128)
    return x.astype(np.complex128)


def nmse_db(h_true: np.ndarray, h_hat: np.ndarray) -> float:
    """Normalized mean squared error in dB (lower is better)."""
    true = _as_complex(h_true)
    hat = _as_complex(h_hat)
    if true.shape != hat.shape:
        raise ValueError(f"Shape mismatch: {true.shape} vs {hat.shape}.")
    numerator = np.sum(np.abs(true - hat) ** 2)
    denominator = np.sum(np.abs(true) ** 2)
    if denominator == 0:
        return float("inf")
    return float(10.0 * np.log10(max(numerator / denominator, 1e-20)))


def cosine_similarity(h_true: np.ndarray, h_hat: np.ndarray) -> float:
    """Mean cosine similarity over the leading axis (real or complex)."""
    true = _as_complex(h_true)
    hat = _as_complex(h_hat)
    if true.shape != hat.shape:
        raise ValueError(f"Shape mismatch: {true.shape} vs {hat.shape}.")
    true = true.reshape(len(true), -1)
    hat = hat.reshape(len(hat), -1)
    numerator = np.abs(np.sum(true * hat.conj(), axis=-1))
    denominator = np.linalg.norm(true, axis=-1) * np.linalg.norm(hat, axis=-1)
    return float(np.mean(numerator / np.maximum(denominator, 1e-12)))


def generalized_cosine_similarity(h_true: np.ndarray, h_hat: np.ndarray) -> float:
    """GCS as used in 3GPP TR 38.843: ``E[|h^H h_hat|^2 / (|h|^2 |h_hat|^2)]``."""
    true = _as_complex(h_true)
    hat = _as_complex(h_hat)
    true = true.reshape(len(true), -1)
    hat = hat.reshape(len(hat), -1)
    numerator = np.abs(np.sum(true * hat.conj(), axis=-1)) ** 2
    denominator = np.sum(np.abs(true) ** 2, axis=-1) * np.sum(np.abs(hat) ** 2, axis=-1)
    return float(np.mean(numerator / np.maximum(denominator, 1e-12)))


def bit_overhead(bits_per_report: float, reference_bits: float) -> float:
    """Feedback reduction factor relative to a reference report size."""
    if bits_per_report <= 0:
        raise ValueError("bits_per_report must be positive.")
    return float(reference_bits / bits_per_report)


def throughput_retained_percent(se_reconstructed: float, se_perfect: float) -> float:
    """Percentage of the perfect-CSI spectral efficiency retained."""
    if se_perfect <= 0:
        return 0.0
    return float(100.0 * se_reconstructed / se_perfect)


def summarize(h_true: np.ndarray, h_hat: np.ndarray) -> dict[str, float]:
    """Convenience bundle of NMSE, cosine similarity and GCS."""
    return {
        "nmse_db": nmse_db(h_true, h_hat),
        "cosine": cosine_similarity(h_true, h_hat),
        "gcs": generalized_cosine_similarity(h_true, h_hat),
    }
