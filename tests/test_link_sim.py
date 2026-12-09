"""Unit tests for TS 38.214 Clause 5.1.3.2 TBS and downlink link evaluation."""

import numpy as np
import pytest

from csicodec.data.deepmimo import DeepMIMOConfig, build_deepmimo_suite
from csicodec.sim.downlink import LinkConfig, compute_tbs, evaluate_downlink_link


def test_tbs_boundaries_and_monotonicity() -> None:
    # Low-payload <= 3824 path vs > 3824 LDPC-aligned path
    tbs_small = compute_tbs(
        n_prb=4,
        n_symbols_per_slot=12,
        n_dmrs_re_per_prb=12,
        modulation_order=2,
        code_rate_x1024=193,
    )
    tbs_large = compute_tbs(
        n_prb=52,
        n_symbols_per_slot=12,
        n_dmrs_re_per_prb=12,
        modulation_order=8,
        code_rate_x1024=948,
    )
    assert 24 <= tbs_small <= 3824
    assert tbs_large > 3824
    assert tbs_large > tbs_small


def test_perfect_csi_beats_noisy_csi_in_link_simulator() -> None:
    cfg = DeepMIMOConfig(n_tx=32, n_subcarriers=64, seed=42)
    bundles, _ = build_deepmimo_suite(cfg=cfg, n_train=8, n_val=4, n_test=8)
    h_true = bundles["test"].complex_channels
    assert h_true is not None

    rng = np.random.default_rng(7)
    h_noisy = h_true + 1.5 * (rng.normal(size=h_true.shape) + 1j * rng.normal(size=h_true.shape))

    perfect = evaluate_downlink_link(h_true, h_true, cfg=LinkConfig(snr_db=10.0))
    noisy = evaluate_downlink_link(h_true, h_noisy, cfg=LinkConfig(snr_db=10.0))
    assert perfect.spectral_efficiency_bps_hz >= noisy.spectral_efficiency_bps_hz
    assert perfect.bler_violation_rate == 0.0


def test_perfect_csi_is_scale_invariant_across_empty_taps() -> None:
    """Empty delay taps must not drag the mean SINR down (squared GCS, not raw gain)."""
    rng = np.random.default_rng(0)
    h = rng.normal(size=(4, 32, 32)) + 1j * rng.normal(size=(4, 32, 32))
    h[:, 6:, :] *= 1e-9

    perfect = evaluate_downlink_link(h, h, cfg=LinkConfig(snr_db=10.0))
    assert perfect.mean_sinr_db == pytest.approx(10.0, abs=1e-6)
    assert perfect.bler_violation_rate == 0.0

    noisy = h + 0.5 * (rng.normal(size=h.shape) + 1j * rng.normal(size=h.shape))
    degraded = evaluate_downlink_link(h, noisy, cfg=LinkConfig(snr_db=10.0))
    assert degraded.mean_sinr_db < perfect.mean_sinr_db
