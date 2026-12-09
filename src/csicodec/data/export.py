"""CSI export utility for DeepMIMO / Sionna exports consumed by csi-codec.

Writes ray-traced spatial-frequency channels alongside explicit angular-delay
tensors, pinned split seeds, and mandatory provenance tags.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


def export_csi_splits_npz(
    channels_sf: np.ndarray,
    out_path: str | Path,
    scenario: str,
    carrier_hz: float,
    velocity_kmh: float = 0.0,
    n_delay_trunc: int = 32,
    train_frac: float = 0.7,
    val_frac: float = 0.15,
    seed: int = 42,
    domain: str = "ray_traced",
) -> Path:
    """Export ``(N, n_subcarriers, n_tx)`` complex CSI into a self-contained ``.npz`` archive.

    Args:
        channels_sf: Complex spatial-frequency CSI tensor ``(N, n_sc, n_tx)``.
        out_path: Destination ``.npz`` file path.
        scenario: Source scenario identifier (e.g. ``"O1_3p5"``).
        carrier_hz: Carrier frequency in Hz.
        velocity_kmh: UE speed in km/h.
        n_delay_trunc: Number of angular-delay taps to retain.
        train_frac: Fraction assigned to ``train`` split.
        val_frac: Fraction assigned to ``val`` split (remainder goes to ``test``).
        seed: Pinned random seed for split permutation.
        domain: Explicit provenance tag (e.g. ``"ray_traced"``).
    """
    if not np.iscomplexobj(channels_sf) or channels_sf.ndim != 3:
        raise ValueError(f"Expected 3D complex tensor (N, N_c, N_t), got {channels_sf.shape}.")

    rng = np.random.default_rng(seed)
    n_total = len(channels_sf)
    perm = rng.permutation(n_total)
    n_train = int(n_total * train_frac)
    n_val = int(n_total * val_frac)

    h_ad = np.fft.ifft(channels_sf, axis=-2, norm="ortho")
    h_ad = np.fft.fft(h_ad, axis=-1, norm="ortho")[..., :n_delay_trunc, :]
    h_ad_ri = np.stack([h_ad.real, h_ad.imag], axis=1).astype(np.float32)

    idx_train = perm[:n_train]
    idx_val = perm[n_train : n_train + n_val]
    idx_test = perm[n_train + n_val :]

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "train_ad": h_ad_ri[idx_train],
        "val_ad": h_ad_ri[idx_val],
        "test_ad": h_ad_ri[idx_test],
        "test_sf": channels_sf[idx_test].astype(np.complex64),
        "scenario": np.array(scenario),
        "domain": np.array(domain),
        "carrier_hz": np.array(carrier_hz, dtype=np.float64),
        "velocity_kmh": np.array(velocity_kmh, dtype=np.float64),
        "seed": np.array(seed, dtype=np.int64),
    }
    np.savez_compressed(out, **payload)
    return out
