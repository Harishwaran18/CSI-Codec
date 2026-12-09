"""Unit tests for angular-delay transforms and normalisation."""

import numpy as np

from csicodec.data.preprocessing import (
    angular_delay_to_spatial_freq,
    complex_to_ri,
    minmax_denormalize,
    minmax_normalize,
    ri_to_complex,
    spatial_freq_to_angular_delay,
)


def test_angular_delay_roundtrip_is_invertible() -> None:
    rng = np.random.default_rng(3)
    channels = rng.normal(size=(4, 32, 32)) + 1j * rng.normal(size=(4, 32, 32))
    samples = spatial_freq_to_angular_delay(channels, n_delay=32)
    assert samples.shape == (4, 2, 32, 32)
    recovered = angular_delay_to_spatial_freq(samples, n_subcarriers=32)
    assert np.allclose(recovered, channels, atol=1e-5)


def test_truncated_taps_still_reconstruct_shape() -> None:
    rng = np.random.default_rng(4)
    channels = rng.normal(size=(2, 64, 16)) + 1j * rng.normal(size=(2, 64, 16))
    samples = spatial_freq_to_angular_delay(channels, n_delay=32)
    recovered = angular_delay_to_spatial_freq(samples, n_subcarriers=64)
    assert recovered.shape == channels.shape


def test_ri_and_minmax_helpers() -> None:
    channels = np.array([[1 + 2j, -3j]], dtype=np.complex64)
    ri = complex_to_ri(channels)
    assert np.allclose(ri_to_complex(ri), channels)
    normalized, metadata = minmax_normalize(ri)
    assert normalized.min() >= 0.0 and normalized.max() <= 1.0
    assert np.allclose(minmax_denormalize(normalized, metadata), ri, atol=1e-6)
