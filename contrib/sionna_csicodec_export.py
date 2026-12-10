#!/usr/bin/env python3
"""Export Sionna RT channels into a csi-codec archive.

Three input modes:

``--scene``      run Sionna's ``PathSolver`` on a minimal scene (needs ``pip install sionna``).
``--from-npz``   reuse a pre-computed CIR saved as ``a`` (n_samples, n_tx, n_paths) and
                 ``tau`` (n_samples, n_paths), e.g. from a GPU ray-tracing job.
``--synthetic``  generate a deterministic three-path CIR without Sionna, to check the
                 pipeline and the archive format.

Every mode funnels through :func:`cir_to_csi` and
:func:`csicodec.data.export.export_csi_splits_npz`, so the output is byte-compatible with
``csicodec export`` and carries ``domain="ray_traced"``.

Usage::

    python contrib/sionna_csicodec_export.py --scene --n-samples 512 --out data/sionna_rt.npz
    python contrib/sionna_csicodec_export.py --from-npz cir.npz --out data/sionna_rt.npz
    python contrib/sionna_csicodec_export.py --synthetic --out /tmp/synthetic_rt.npz
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from csicodec.data.export import export_csi_splits_npz

SIONNA_MISSING_HINT = (
    "Sionna is not installed. Install it with `pip install sionna` (TensorFlow >= 2.16) or "
    "export a CIR from another machine and pass it with --from-npz. "
    "To check the pipeline without Sionna, use --synthetic."
)


class SionnaUnavailable(RuntimeError):
    """Raised when ``--scene`` is requested without the optional Sionna dependency."""


def cir_to_csi(
    a: np.ndarray,
    tau: np.ndarray,
    n_subcarriers: int = 64,
    subcarrier_spacing_hz: float = 30e3,
) -> np.ndarray:
    """Convert a reduced CIR into ``(n_samples, n_subcarriers, n_tx)`` spatial-frequency CSI.

    Args:
        a: Complex path coefficients ``(n_samples, n_tx, n_paths)``.
        tau: Path delays in seconds ``(n_samples, n_paths)``.
        n_subcarriers: Number of subcarriers to synthesise.
        subcarrier_spacing_hz: Subcarrier spacing used for the delay-to-frequency map.

    Returns:
        Complex64 tensor ``(n_samples, n_subcarriers, n_tx)``.
    """
    a = np.asarray(a, dtype=np.complex128)
    tau = np.asarray(tau, dtype=np.float64)
    if a.ndim != 3 or tau.ndim != 2:
        raise ValueError(
            f"Expected a (n_samples, n_tx, n_paths) and tau (n_samples, n_paths), "
            f"got {a.shape} and {tau.shape}."
        )
    if a.shape[0] != tau.shape[0] or a.shape[2] != tau.shape[1]:
        raise ValueError(f"Path axis mismatch between a {a.shape} and tau {tau.shape}.")

    offsets = np.arange(n_subcarriers) - n_subcarriers // 2
    frequencies = offsets * subcarrier_spacing_hz
    # (n_samples, n_paths, n_subcarriers)
    rotation = np.exp(-2j * np.pi * tau[:, :, None] * frequencies[None, None, :])
    # (n_samples, n_tx, n_paths) x (n_samples, n_paths, n_subcarriers)
    h_sf = np.einsum("stp,spf->sft", a, rotation)
    return h_sf.astype(np.complex64)


def synthetic_cir(
    n_samples: int = 64, n_tx: int = 32, seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic three-path CIR with a per-sample random phase ramp."""
    rng = np.random.default_rng(seed)
    n_paths = 3
    tau = np.sort(rng.uniform(0.0, 300e-9, size=(n_samples, n_paths)), axis=1)
    angle = rng.uniform(-np.pi, np.pi, size=(n_samples, n_paths))
    antenna = np.arange(n_tx)[None, :, None]
    a = np.exp(1j * (angle[:, None, :] + np.pi * antenna * np.sin(angle)[:, None, :] / 2))
    a *= rng.uniform(0.5, 1.0, size=(n_samples, 1, n_paths))
    return a.astype(np.complex64), tau


def cir_from_sionna_scene(
    n_samples: int = 256,
    carrier_hz: float = 3.5e9,
    n_tx: int = 32,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Run Sionna RT on a minimal scene and return a reduced ``(a, tau)`` pair.

    The scene is a 20 m x 20 m ground plane with a transmitter, a receiver grid and two
    perfectly reflecting walls. Adapt the geometry for your own study; the export path
    below only needs ``a`` and ``tau``.
    """
    try:
        from sionna.rt import (  # type: ignore[import-not-found]
            PathSolver,
            PlanarArray,
            Receiver,
            Scene,
            Transmitter,
        )
    except ImportError as exc:  # pragma: no cover - depends on the optional dependency
        raise SionnaUnavailable(SIONNA_MISSING_HINT) from exc

    scene = Scene()
    scene.frequency = carrier_hz
    scene.tx_array = PlanarArray(num_rows=1, num_cols=n_tx, vertical_spacing=0.5, pattern="iso")
    scene.rx_array = PlanarArray(num_rows=1, num_cols=1, vertical_spacing=0.5, pattern="iso")

    scene.add(Transmitter(name="tx", position=[-10.0, 0.0, 5.0]))
    rng = np.random.default_rng(seed)
    for index in range(n_samples):
        position = [float(rng.uniform(-8.0, 8.0)), float(rng.uniform(-8.0, 8.0)), 1.5]
        scene.add(Receiver(name=f"rx_{index}", position=position))

    solver = PathSolver()
    paths = solver(scene, max_depth=2, los=True, specular_reflection=True, diffuse_reflection=False)

    a = np.asarray(paths.a)  # (n_rx, n_tx, n_tx_ant, n_paths, n_time)
    tau = np.asarray(paths.tau)  # (n_rx, n_paths, n_time)
    a = a[:, 0, :, :, 0].transpose(0, 2, 1)  # (n_samples, n_tx_ant, n_paths)
    tau = tau[:, :, 0]  # (n_samples, n_paths)
    return a.astype(np.complex64), tau


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--scene", action="store_true", help="Run Sionna RT (default).")
    source.add_argument("--from-npz", type=Path, default=None, help="Load a saved CIR archive.")
    source.add_argument("--synthetic", action="store_true", help="Generate a toy CIR, no Sionna.")
    parser.add_argument("--n-samples", type=int, default=256)
    parser.add_argument("--n-tx", type=int, default=32)
    parser.add_argument("--n-subcarriers", type=int, default=64)
    parser.add_argument("--n-delay", type=int, default=32)
    parser.add_argument("--scs-hz", type=float, default=30e3)
    parser.add_argument("--carrier-hz", type=float, default=3.5e9)
    parser.add_argument("--scenario", default="sionna_rt")
    parser.add_argument("--velocity-kmh", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=Path("data/sionna_rt.npz"))
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.from_npz is not None:
        archive = np.load(args.from_npz, allow_pickle=False)
        a, tau = archive["a"], archive["tau"]
    elif args.synthetic:
        a, tau = synthetic_cir(n_samples=args.n_samples, n_tx=args.n_tx, seed=args.seed)
    else:
        try:
            a, tau = cir_from_sionna_scene(
                n_samples=args.n_samples,
                carrier_hz=args.carrier_hz,
                n_tx=args.n_tx,
                seed=args.seed,
            )
        except SionnaUnavailable as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2

    channels = cir_to_csi(
        a,
        tau,
        n_subcarriers=args.n_subcarriers,
        subcarrier_spacing_hz=args.scs_hz,
    )
    path = export_csi_splits_npz(
        channels,
        args.out,
        scenario=args.scenario,
        carrier_hz=args.carrier_hz,
        velocity_kmh=args.velocity_kmh,
        n_delay_trunc=args.n_delay,
        seed=args.seed,
        domain="ray_traced",
    )
    print(
        f"Wrote {path} ({len(channels)} samples, {args.n_subcarriers} subcarriers, "
        f"{channels.shape[-1]} tx antennas, domain=ray_traced)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
