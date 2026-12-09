"""Round-trip tests for the export pipeline, COST2100 fallback and CLI subcommands."""

from __future__ import annotations

import json

import numpy as np
import pytest

from csicodec.api import CodecError, CSICodec
from csicodec.cli import main
from csicodec.data.cost2100 import Cost2100Config, load_cost2100
from csicodec.data.deepmimo import DeepMIMOConfig, generate_channels, load_deepmimo_export
from csicodec.data.export import export_csi_splits_npz
from csicodec.data.provenance import ChannelDomain


def test_export_round_trip_preserves_provenance(tmp_path) -> None:
    cfg = DeepMIMOConfig(n_tx=8, n_subcarriers=16, n_delay=8, seed=7)
    channels = generate_channels(cfg, 40, seed=7)

    path = export_csi_splits_npz(
        channels,
        tmp_path / "export.npz",
        scenario="O1_3p5",
        carrier_hz=3.5e9,
        velocity_kmh=30.0,
        n_delay_trunc=8,
        seed=7,
    )

    bundles = load_deepmimo_export(path)
    assert set(bundles) >= {"train", "val", "test"}
    assert bundles["test"].domain is ChannelDomain.RAY_TRACED
    assert bundles["test"].samples.shape[1:] == (2, 8, 8)
    assert bundles["test"].metadata["scenario"] == "O1_3p5"
    assert bundles["test"].metadata["velocity_kmh"] == pytest.approx(30.0)
    total = sum(len(bundle.samples) for bundle in bundles.values())
    assert total == len(channels)


def test_export_rejects_non_complex_input(tmp_path) -> None:
    with pytest.raises(ValueError):
        export_csi_splits_npz(
            np.zeros((4, 8, 8), dtype=np.float32),
            tmp_path / "bad.npz",
            scenario="O1_3p5",
            carrier_hz=3.5e9,
        )


def test_cost2100_offline_fallback_is_labelled() -> None:
    bundles, metadata = load_cost2100(
        data_dir=None,
        cfg=Cost2100Config(scenario="indoor", n_tx=8, n_subcarriers=16, n_delay=16),
        n_train=8,
    )
    assert "test" in bundles
    assert metadata["synthetic"] is True
    assert bundles["train"].domain in {ChannelDomain.SIMULATED_COST2100, ChannelDomain.RAY_TRACED}


def test_cost2100_rejects_unknown_scenario() -> None:
    with pytest.raises(ValueError):
        Cost2100Config(scenario="outdoor_xxx")


def test_malformed_bitstream_raises(tmp_path) -> None:
    codec = CSICodec.load("vae-4bit", img_height=8, img_width=8, seed=0)
    with pytest.raises(CodecError):
        codec.decompress_bits(b"not-a-csi-codec-bitstream")

    x = np.random.default_rng(0).uniform(0, 1, size=(2, 2, 8, 8)).astype(np.float32)
    bitstream, _ = codec.compress_bits(x)
    truncated = bitstream[: len(bitstream) // 2]
    with pytest.raises(CodecError):
        codec.decompress_bits(truncated)


def test_cli_export_and_evaluate(tmp_path) -> None:
    exported = tmp_path / "channels.npz"
    assert (
        main(
            [
                "export",
                "--out",
                str(exported),
                "--n-samples",
                "24",
                "--n-tx",
                "8",
                "--n-subcarriers",
                "16",
                "--n-delay",
                "8",
            ]
        )
        == 0
    )
    assert exported.exists()

    report = tmp_path / "shift.json"
    assert (
        main(
            [
                "evaluate",
                "--preset",
                "type2-nr",
                "--n-test",
                "4",
                "--n-tx",
                "8",
                "--n-subcarriers",
                "16",
                "--n-delay",
                "8",
                "--out",
                str(report),
            ]
        )
        == 0
    )
    payload = json.loads(report.read_text())
    assert "test" in payload["results"]
    assert "mobility_60kmh" in payload["results"]


def test_cli_train_writes_checkpoint(tmp_path) -> None:
    code = main(
        [
            "train",
            "--preset",
            "vae-4bit",
            "--epochs",
            "1",
            "--n-train",
            "8",
            "--n-val",
            "4",
            "--n-tx",
            "8",
            "--n-subcarriers",
            "16",
            "--n-delay",
            "8",
            "--out-dir",
            str(tmp_path),
        ]
    )
    assert code == 0
    assert (tmp_path / "vae-4bit.pt").exists()
    history = json.loads((tmp_path / "vae-4bit_history.json").read_text())
    assert history["epochs"] == 1
