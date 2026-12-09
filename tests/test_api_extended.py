"""Tests for preset discovery, persistence and error handling of CSICodec."""

import numpy as np
import pytest

from csicodec import CSICodec
from csicodec.api import PRESETS, CodecError, available_presets


def test_available_presets_cover_documented_names() -> None:
    names = set(available_presets())
    assert {"vae-4bit", "vae-8bit", "vae-16bit", "csinet-8bit", "crnet-8bit", "type2-nr"} <= names
    assert all(PRESETS[name].description for name in names)


def test_unknown_preset_raises() -> None:
    with pytest.raises(CodecError):
        CSICodec.load("does-not-exist")


def test_shape_mismatch_raises() -> None:
    codec = CSICodec.load("csinet-8bit", img_height=32, img_width=32)
    with pytest.raises(CodecError):
        codec.compress_bits(np.zeros((2, 2, 16, 16), dtype=np.float32))


def test_bad_bitstream_raises() -> None:
    codec = CSICodec.load("csinet-8bit")
    with pytest.raises(CodecError):
        codec.decompress_bits(b"not-a-bitstream")


def test_save_and_reload_roundtrip(tmp_path) -> None:
    codec = CSICodec.load("vae-8bit", seed=7)
    x = np.random.default_rng(0).uniform(0, 1, size=(2, 2, 32, 32)).astype(np.float32)
    bitstream, _ = codec.compress_bits(x)

    path = codec.save(tmp_path / "vae.pt")
    reloaded = CSICodec.load("vae-8bit", seed=7, checkpoint=path)
    assert np.array_equal(
        reloaded.decompress_bits(bitstream, shape=x.shape),
        codec.decompress_bits(bitstream, shape=x.shape),
    )
    assert "vae-8bit" in repr(reloaded)
    assert reloaded.describe()["kind"] == "neural"


def test_type2_codec_has_no_trainable_weights() -> None:
    codec = CSICodec.load("type2-nr")
    with pytest.raises(CodecError):
        codec.encode(np.zeros((1, 2, 32, 32), dtype=np.float32))
    assert codec.is_type2
