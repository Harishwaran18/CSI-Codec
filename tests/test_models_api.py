"""Unit tests for public CSICodec API, bitstream compression, and mobility splits."""

import numpy as np
import pytest

from csicodec import CSICodec
from csicodec.data.deepmimo import DeepMIMOConfig, build_deepmimo_suite
from csicodec.models.csinet import verify_csinet_gate


@pytest.mark.parametrize(
    "preset",
    ["vae-4bit", "vae-8bit", "vae-16bit", "csinet-8bit", "crnet-8bit", "transnet-8bit"],
)
def test_codec_load_and_bitstream_roundtrip(preset: str) -> None:
    codec = CSICodec.load(preset, img_height=32, img_width=32, seed=42)
    rng = np.random.default_rng(42)
    x = rng.uniform(0.0, 1.0, size=(4, 2, 32, 32)).astype(np.float32)

    bitstream, bits_per_sample = codec.compress_bits(x)
    x_hat = codec.decompress_bits(bitstream, shape=x.shape)

    assert bits_per_sample > 0.0
    assert x_hat.shape == x.shape
    assert np.all((x_hat >= 0.0) & (x_hat <= 1.0))


def test_mobility_splits_exist_for_30_60_120_kmh() -> None:
    cfg = DeepMIMOConfig(n_tx=32, n_subcarriers=64, seed=42)
    bundles, _ = build_deepmimo_suite(cfg=cfg, n_train=8, n_val=4, n_test=4)
    assert bundles["mobility_30kmh"].velocity_kmh == 30.0
    assert bundles["mobility_60kmh"].velocity_kmh == 60.0
    assert bundles["mobility_120kmh"].velocity_kmh == 120.0
    assert bundles["measured_like"].domain.value == "measured_like"


def test_csinet_gate_checker() -> None:
    ok = verify_csinet_gate("indoor", "1/16", 0.925)
    fail = verify_csinet_gate("indoor", "1/16", 0.85)
    assert ok.passed is True
    assert fail.passed is False


def test_transnet_matches_the_shared_model_interface() -> None:
    import torch

    from csicodec.models import TransNet

    model = TransNet(latent_dim=64, img_height=16, img_width=16)
    x = torch.rand(3, 2, 16, 16)

    latent = model.encode(x)
    assert latent.shape == (3, 64)
    assert torch.all(latent.abs() <= 1.0)

    out = model.decode(latent)
    assert out.shape == x.shape
    assert torch.all((out >= 0.0) & (out <= 1.0))


def test_transnet_preset_roundtrip_and_bit_accounting() -> None:
    codec = CSICodec.load("transnet-8bit", img_height=32, img_width=32, seed=7)
    rng = np.random.default_rng(7)
    x = rng.uniform(0.0, 1.0, size=(2, 2, 32, 32)).astype(np.float32)

    bitstream, bits_per_sample = codec.compress_bits(x)
    x_hat = codec.decompress_bits(bitstream, shape=x.shape)

    payload_bits = 8 * codec.model.latent_dim
    assert payload_bits <= bits_per_sample < 1.2 * payload_bits
    assert x_hat.shape == x.shape
