"""Angular-delay <-> spatial-frequency transforms and CSI normalisation."""

from __future__ import annotations

import numpy as np


def spatial_freq_to_angular_delay(channels_sf: np.ndarray, n_delay: int = 32) -> np.ndarray:
    """Convert complex ``(N, n_subcarriers, n_tx)`` CSI to real angular-delay samples.

    A delay-domain IFFT is taken over the subcarrier axis and a spatial DFT over
    the antenna axis, then the first ``n_delay`` taps are kept (dominant paths).

    Returns:
        ``(N, 2, n_delay, n_tx)`` float32 tensor with the real/imaginary parts.
    """
    h = np.asarray(channels_sf)
    if not np.iscomplexobj(h):
        raise ValueError("channels_sf must be complex-valued (N, n_subcarriers, n_tx).")
    if h.ndim != 3:
        raise ValueError(f"Expected 3D CSI tensor, got {h.shape}.")
    if not 1 <= n_delay <= h.shape[-2]:
        raise ValueError(f"n_delay={n_delay} must be in [1, {h.shape[-2]}].")

    delay = np.fft.ifft(h, axis=-2, norm="ortho")
    angular = np.fft.fft(delay, axis=-1, norm="ortho")[..., :n_delay, :]
    return np.stack([angular.real, angular.imag], axis=1).astype(np.float32)


def angular_delay_to_spatial_freq(
    samples: np.ndarray, n_subcarriers: int | None = None
) -> np.ndarray:
    """Invert :func:`spatial_freq_to_angular_delay` (zero-padding truncated taps)."""
    x = np.asarray(samples)
    if x.ndim != 4 or x.shape[1] != 2:
        raise ValueError(f"Expected (N, 2, n_delay, n_tx) samples, got {x.shape}.")

    angular = x[:, 0] + 1j * x[:, 1]
    n_sc = int(n_subcarriers if n_subcarriers is not None else angular.shape[-2])
    if n_sc > angular.shape[-2]:
        pad = np.zeros((*angular.shape[:-2], n_sc - angular.shape[-2], angular.shape[-1]))
        angular = np.concatenate([angular, pad.astype(angular.dtype)], axis=-2)
    elif n_sc < angular.shape[-2]:
        angular = angular[..., :n_sc, :]

    delay = np.fft.ifft(angular, axis=-1, norm="ortho")
    return np.fft.fft(delay, axis=-2, norm="ortho").astype(np.complex64)


def minmax_normalize(samples: np.ndarray, eps: float = 1e-8) -> tuple[np.ndarray, dict]:
    """Map real-valued samples into ``[0, 1]`` and return the scaling metadata."""
    x = np.asarray(samples, dtype=np.float32)
    lo = float(x.min())
    hi = float(x.max())
    scale = hi - lo if hi - lo > eps else 1.0
    return (x - lo) / scale, {"min": lo, "max": hi}


def minmax_denormalize(samples: np.ndarray, metadata: dict) -> np.ndarray:
    """Undo :func:`minmax_normalize`."""
    x = np.asarray(samples, dtype=np.float32)
    return x * (metadata["max"] - metadata["min"]) + metadata["min"]


def standardize_with(samples: np.ndarray, metadata: dict) -> np.ndarray:
    """Apply previously fitted standardisation statistics to ``samples``."""
    clip = float(metadata["clip"])
    x = np.asarray(samples, dtype=np.float32)
    scaled = np.clip((x - metadata["mean"]) / metadata["std"], -clip, clip)
    return (scaled / (2.0 * clip) + 0.5).astype(np.float32)


def standardize(samples: np.ndarray, clip: float = 3.0) -> tuple[np.ndarray, dict]:
    """Zero-mean/unit-variance standardisation mapped into ``[0, 1]``.

    Values are clipped at ``+-clip`` standard deviations before the affine map, so
    sparse, heavy-tailed angular-delay CSI keeps its dynamic range instead of
    being flattened by a single outlier (which plain min-max scaling does).
    """
    x = np.asarray(samples, dtype=np.float32)
    metadata = {"mean": float(x.mean()), "std": float(x.std()) or 1.0, "clip": float(clip)}
    return standardize_with(x, metadata), metadata


def destandardize(samples: np.ndarray, metadata: dict) -> np.ndarray:
    """Undo :func:`standardize`."""
    x = np.asarray(samples, dtype=np.float32)
    clip = float(metadata["clip"])
    return ((x - 0.5) * 2.0 * clip) * metadata["std"] + metadata["mean"]


def complex_to_ri(channels: np.ndarray) -> np.ndarray:
    """Stack complex CSI into a ``(N, 2, ...)`` real/imaginary tensor."""
    h = np.asarray(channels)
    return np.stack([h.real, h.imag], axis=1).astype(np.float32)


def ri_to_complex(samples: np.ndarray) -> np.ndarray:
    """Combine a ``(N, 2, ...)`` real/imaginary tensor into complex CSI."""
    x = np.asarray(samples)
    return (x[:, 0] + 1j * x[:, 1]).astype(np.complex64)
