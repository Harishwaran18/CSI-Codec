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
    assert precoder.shape == (64, 1, 64)
    norms = np.linalg.norm(precoder[:, 0, :], axis=-1)
    assert np.allclose(norms, 1.0, atol=1e-5)

    # Beamforming gain should strictly exceed random isotropic precoding
    rng = np.random.default_rng(0)
    w_rand = rng.normal(size=(64, 64)) + 1j * rng.normal(size=(64, 64))
    w_rand /= np.linalg.norm(w_rand, axis=-1, keepdims=True)
    gain_t2 = np.mean(np.abs(np.sum(h_sf * precoder[:, 0, :], axis=-1)) ** 2)
    gain_rand = np.mean(np.abs(np.sum(h_sf * w_rand, axis=-1)) ** 2)
    assert gain_t2 > gain_rand


def _rank2_fixture() -> tuple[np.ndarray, TypeIIConfig]:
    cfg = DeepMIMOConfig(n_tx=64, n_subcarriers=64, seed=7)
    bundles, _ = build_deepmimo_suite(cfg=cfg, n_train=4, n_val=2, n_test=4)
    return bundles["test"].complex_channels[0], TypeIIConfig(
        n1=8, n2=4, o1=4, o2=4, num_beams_l=4, n_psk=8, n_subbands=8, rank=2
    )


def _derived_part2(report) -> int:
    """Part-2 bits implied by the quantized non-zero coefficients of each layer."""
    per_sb_bits = report.config.phase_bits + int(report.config.subband_amplitude)
    return report.config.n_subbands * sum(
        (int(layer.nonzero_mask.sum()) - 1) * per_sb_bits for layer in report.layers
    )


def test_rank2_bit_accounting_is_derived_from_quantized_fields() -> None:
    h_sf, cfg_rank2 = _rank2_fixture()
    cfg_rank1 = TypeIIConfig(**{**cfg_rank2.__dict__, "rank": 1})
    report2 = TypeIICodebook(cfg_rank2).encode_channel(h_sf)
    report1 = TypeIICodebook(cfg_rank1).encode_channel(h_sf)

    assert report2.rank == 2
    # Part-1 fields (beams, strongest coefficient, bitmap, wideband amplitude)
    # have fixed widths, so they scale exactly with the number of layers.
    assert report2.bits_part1 == 2 * report1.bits_part1
    # Part-2 depends on how many coefficients survive the bitmap per layer.
    assert report2.bits_part2 == _derived_part2(report2)
    assert report1.bits_part2 == _derived_part2(report1)
    assert report2.bits_total == report2.bits_part1 + report2.bits_part2
    assert report2.bits_total > report1.bits_total


def test_rank2_layers_are_unit_norm_and_near_orthogonal() -> None:
    h_sf, cfg = _rank2_fixture()
    codebook = TypeIICodebook(cfg)
    report = codebook.encode_channel(h_sf)
    precoder = codebook.decode_precoder(report, n_subcarriers=h_sf.shape[0])

    assert precoder.shape == (h_sf.shape[0], 2, cfg.n_ports)
    assert np.allclose(np.linalg.norm(precoder, axis=-1), 1.0, atol=1e-5)

    overlap = np.abs(np.sum(precoder[:, 0, :] * precoder[:, 1, :].conj(), axis=-1))
    assert overlap.mean() < 0.5


def test_rank2_pack_unpack_round_trip() -> None:
    h_sf, cfg = _rank2_fixture()
    codebook = TypeIICodebook(cfg)
    report = codebook.encode_channel(h_sf)
    restored = TypeIICodebook.unpack_report(codebook.pack_report(report))

    assert restored.rank == report.rank == 2
    assert restored.bits_total == report.bits_total
    assert restored.config.rank == 2
    for original, copy in zip(report.layers, restored.layers, strict=True):
        assert original.beam_indices == copy.beam_indices
        assert original.strongest_index == copy.strongest_index
        assert np.array_equal(original.nonzero_mask, copy.nonzero_mask)
        assert np.array_equal(original.wideband_indices, copy.wideband_indices)
        assert np.array_equal(original.phase_indices, copy.phase_indices)


def test_rank_validation_rejects_unsupported_values() -> None:
    import pytest

    with pytest.raises(ValueError, match="rank must be 1 or 2"):
        TypeIIConfig(rank=3)
