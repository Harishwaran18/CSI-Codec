"""Check ONNX output against the public continuous neural codec API."""

from pathlib import Path

import numpy as np
import pytest

from csicodec import PRESETS, CSICodec
from csicodec.cli import main
from csicodec.data.deepmimo import DeepMIMOConfig, build_deepmimo_suite
from csicodec.data.preprocessing import standardize, standardize_with
from csicodec.export.onnx import export_onnx


@pytest.mark.parametrize("preset", [p for p, spec in PRESETS.items() if spec.kind == "neural"])
def test_onnx_matches_codec(tmp_path: Path, preset: str) -> None:
    ort = pytest.importorskip("onnxruntime")
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxscript")
    bundles, _ = build_deepmimo_suite(cfg=DeepMIMOConfig(seed=42), n_train=4, n_val=4, n_test=4)
    _, scale = standardize(bundles["train"].samples)
    csi = standardize_with(bundles["test"].samples[:3], scale)

    encoder, decoder = export_onnx(preset, tmp_path)
    codec = CSICodec.load(preset)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    sessions = []
    for path in (encoder, decoder):
        onnx.checker.check_model(str(path))
        sessions.append(
            ort.InferenceSession(
                str(path), sess_options=options, providers=["CPUExecutionProvider"]
            )
        )
    for batch in (csi[:1], csi):
        (latent,) = sessions[0].run(["latent"], {"csi": batch})
        (reconstructed,) = sessions[1].run(["csi"], {"latent": latent})
        expected_latent = codec.encode(batch)
        np.testing.assert_allclose(latent, expected_latent, rtol=0, atol=1e-5)
        np.testing.assert_allclose(reconstructed, codec.decode(expected_latent), rtol=0, atol=1e-5)


def test_onnx_rejects_codebook_without_creating_files(tmp_path: Path) -> None:
    with pytest.raises(NotImplementedError, match="not a neural codec"):
        export_onnx("type2-nr", tmp_path)
    assert not list(tmp_path.iterdir())


def test_onnx_cli_creates_two_files(tmp_path: Path) -> None:
    pytest.importorskip("onnx")
    pytest.importorskip("onnxscript")
    pytest.importorskip("onnxruntime")
    assert main(["export-onnx", "--preset", "vae-8bit", "--out", str(tmp_path)]) == 0
    assert {path.name for path in tmp_path.iterdir()} == {"encoder.onnx", "decoder.onnx"}
