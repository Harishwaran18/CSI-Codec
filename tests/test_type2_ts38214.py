"""Unit tests for TS 38.214 Type-II codebook reference implementation."""

import numpy as np

from csicodec.codebooks.type2_nr import (
    SUBBAND_AMP_LEVELS_1BIT,
    WIDEBAND_AMP_LEVELS_3BIT,
    TypeIICodebook,
    TypeIIConfig,
)
from csicodec.data.deepmimo import DeepMIMOConfig, build_deepmimo_suite


def test_type2_amplitude_tables_match_ts38214() -> None:
    assert np.isclose(WIDEBAND_AMP_LEVELS_3BIT[0], 1.0)
    assert np.isclose(WIDEBAND_AMP_LEVELS_3BIT[1], 1.0 / np.sqrt(2.0))
    assert np.isclose(WIDEBAND_AMP_LEVELS_3BIT[-1], 0.0)
    assert np.allclose(SUBBAND_AMP_LEVELS_1BIT, [1.0, 0.5])


def test_type2_encode_decode_precoder_norm_and_bits() -> None:
    cfg = DeepMIMOConfig(n_tx=64, n_subcarriers=64, seed=42)
    bundles, _ = build_deepmimo_suite(cfg=cfg, n_train=8, n_val=4, n_test=4)
    h_sf = bundles["test"].complex_channels[0]

    cb = TypeIICodebook(TypeIIConfig(n1=8, n2=4, o1=4, o2=4, num_beams_l=4, n_psk=8, n_subbands=8))
    report = cb.encode_channel(h_sf)

    assert len(report.beam_indices) == 4
    assert report.bits_part1 > 0
    assert report.bits_part2 >= 0
    assert report.bits_total == report.bits_part1 + report.bits_part2

    precoder = cb.decode_precoder(report, n_subcarriers=64)
    assert precoder.shape == (64, 64)
    norms = np.linalg.norm(precoder, axis=-1)
    assert np.allclose(norms, 1.0, atol=1e-5)

    # Beamforming gain should strictly exceed random isotropic precoding
    rng = np.random.default_rng(0)
    w_rand = rng.normal(size=(64, 64)) + 1j * rng.normal(size=(64, 64))
    w_rand /= np.linalg.norm(w_rand, axis=-1, keepdims=True)
    gain_t2 = np.mean(np.abs(np.sum(h_sf * precoder, axis=-1)) ** 2)
    gain_rand = np.mean(np.abs(np.sum(h_sf * w_rand, axis=-1)) ** 2)
    assert gain_t2 > gain_rand
