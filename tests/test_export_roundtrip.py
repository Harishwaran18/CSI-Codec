"""Archive contract shared by the DeepMIMO and Sionna export recipes."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from csicodec.data.deepmimo import load_deepmimo_export
from csicodec.data.provenance import ChannelDomain

CONTRIB = Path(__file__).resolve().parents[1] / "contrib"
N_SAMPLES, N_SC, N_TX = 20, 8, 4
SCENARIO, CARRIER_HZ, VELOCITY_KMH, SEED = "roundtrip", 3.7e9, 37.5, 17


@pytest.fixture(params=["deepmimo", "sionna"])
def exported_archive(request, tmp_path: Path) -> Path:
    # Distinct sample amplitudes survive the orthonormal transform, letting us
    # verify disjointness without assuming the exporter's permutation.
    gains = np.arange(1, N_SAMPLES + 1, dtype=np.float32)
    source = tmp_path / "input.npz"
    if request.param == "deepmimo":
        channels = np.broadcast_to(gains[:, None, None], (N_SAMPLES, N_SC, N_TX))
        np.savez(source, channels=channels.astype(np.complex64))
    else:
        a = np.broadcast_to(gains[:, None, None], (N_SAMPLES, N_TX, 1))
        np.savez(source, a=a.astype(np.complex64), tau=np.zeros((N_SAMPLES, 1)))

    output = tmp_path / "export.npz"
    subprocess.run(
        [
            sys.executable,
            str(CONTRIB / f"{request.param}_csicodec_export.py"),
            "--from-npz",
            str(source),
            "--out",
            str(output),
            "--n-subcarriers",
            str(N_SC),
            "--n-delay",
            str(N_SC),
            "--scenario",
            SCENARIO,
            "--carrier-hz",
            str(CARRIER_HZ),
            "--velocity-kmh",
            str(VELOCITY_KMH),
            "--seed",
            str(SEED),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return output


def test_export_archive_contract(exported_archive: Path) -> None:
    with np.load(exported_archive, allow_pickle=False) as archive:
        assert set(archive.files) == {
            "train_ad",
            "val_ad",
            "test_ad",
            "test_sf",
            "scenario",
            "domain",
            "carrier_hz",
            "velocity_kmh",
            "seed",
        }
        rms_by_split = []
        for split, size in (("train", 14), ("val", 3), ("test", 3)):
            samples = archive[f"{split}_ad"]
            assert samples.shape == (size, 2, N_SC, N_TX)
            assert samples.dtype == np.float32
            rms_by_split.append(np.sqrt(np.sum(samples**2, axis=(1, 2, 3)) / (N_SC * N_TX)))
        # A duplicated or dropped sample cannot pass the combined identity check.
        np.testing.assert_allclose(
            np.sort(np.concatenate(rms_by_split)), np.arange(1, N_SAMPLES + 1), rtol=1e-6
        )
        assert archive["test_sf"].shape == (3, N_SC, N_TX)
        assert archive["test_sf"].dtype == np.complex64
        np.testing.assert_allclose(
            np.sqrt(np.mean(np.abs(archive["test_sf"]) ** 2, axis=(1, 2))),
            rms_by_split[-1],
            rtol=1e-6,
        )


def test_load_preserves_export_metadata(exported_archive: Path) -> None:
    bundles = load_deepmimo_export(exported_archive)
    assert set(bundles) == {"train", "val", "test"}
    with np.load(exported_archive, allow_pickle=False) as archive:
        for split, bundle in bundles.items():
            np.testing.assert_array_equal(bundle.samples, archive[f"{split}_ad"])
            assert bundle.scenario == SCENARIO
            assert bundle.domain is ChannelDomain.RAY_TRACED
            assert bundle.seed == SEED
            assert bundle.velocity_kmh == VELOCITY_KMH
            assert bundle.metadata["carrier_hz"] == CARRIER_HZ


def test_load_rejects_tampered_domain(exported_archive: Path, tmp_path: Path) -> None:
    with np.load(exported_archive, allow_pickle=False) as archive:
        payload = dict(archive)
    payload["domain"] = np.array("not_a_domain")
    tampered = tmp_path / "tampered.npz"
    np.savez_compressed(tampered, **payload)

    with pytest.raises(ValueError, match="not_a_domain.*ChannelDomain"):
        load_deepmimo_export(tampered)
