"""Tests for the standalone scripts under ``contrib/``."""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import numpy as np

from csicodec.data.deepmimo import load_deepmimo_export
from csicodec.data.provenance import ChannelDomain

ROOT = Path(__file__).resolve().parents[1]


def _load_contrib(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, ROOT / "contrib" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_sionna_recipe_exports_a_ray_traced_archive(tmp_path) -> None:
    script = _load_contrib("sionna_csicodec_export")
    out = tmp_path / "sionna_rt.npz"

    code = script.main(["--synthetic", "--n-samples", "24", "--out", str(out)])

    assert code == 0
    bundles = load_deepmimo_export(out)
    assert set(bundles) == {"train", "val", "test"}
    assert all(bundle.domain is ChannelDomain.RAY_TRACED for bundle in bundles.values())
    assert all(bundle.samples.shape[1:] == (2, 32, 32) for bundle in bundles.values())


def test_sionna_recipe_reports_the_missing_optional_dependency(tmp_path, capsys) -> None:
    script = _load_contrib("sionna_csicodec_export")

    code = script.main(["--scene", "--n-samples", "4", "--out", str(tmp_path / "x.npz")])

    assert code == 2
    assert "pip install sionna" in capsys.readouterr().err


def test_cir_to_csi_preserves_a_zero_delay_path() -> None:
    script = _load_contrib("sionna_csicodec_export")
    a = np.ones((2, 4, 1), dtype=np.complex64)
    tau = np.zeros((2, 1))

    h_sf = script.cir_to_csi(a, tau, n_subcarriers=8)

    assert h_sf.shape == (2, 8, 4)
    assert np.allclose(np.abs(h_sf), 1.0, atol=1e-5)
