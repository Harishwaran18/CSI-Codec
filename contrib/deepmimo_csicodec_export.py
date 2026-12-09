#!/usr/bin/env python3
"""Export DeepMIMO / Sionna channels into a csi-codec archive.

This is the standalone entry point used for the upstream DeepMIMO/Sionna integration.
It re-uses :func:`csicodec.data.export.export_csi_splits_npz`, so the on-disk format is
identical to the one produced by ``csicodec export``.

Usage::

    python contrib/deepmimo_csicodec_export.py --scenario O1_3p5 --velocity-kmh 60 \
        --n-samples 1024 --out data/O1_3p5_60kmh.npz
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from csicodec.data.deepmimo import DeepMIMOConfig, generate_channels
from csicodec.data.export import export_csi_splits_npz


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", default="O1_3p5")
    parser.add_argument("--carrier-hz", type=float, default=3.5e9)
    parser.add_argument("--n-tx", type=int, default=32)
    parser.add_argument("--n-subcarriers", type=int, default=64)
    parser.add_argument("--n-delay", type=int, default=32)
    parser.add_argument("--n-samples", type=int, default=1024)
    parser.add_argument("--velocity-kmh", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=Path("data/deepmimo_export.npz"))
    parser.add_argument(
        "--from-npz",
        type=Path,
        default=None,
        help="Export an existing complex array of shape (N, n_subcarriers, n_tx) instead.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.from_npz is not None:
        channels = np.load(args.from_npz, allow_pickle=False)
        channels = channels["channels"] if isinstance(channels, np.lib.npyio.NpzFile) else channels
    else:
        cfg = DeepMIMOConfig(
            n_tx=args.n_tx,
            n_subcarriers=args.n_subcarriers,
            n_delay=args.n_delay,
            scenario=args.scenario,
            carrier_hz=args.carrier_hz,
            seed=args.seed,
        )
        channels = generate_channels(
            cfg, args.n_samples, velocity_kmh=args.velocity_kmh, seed=args.seed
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
    print(f"Wrote {path} ({len(channels)} channels, scenario={args.scenario})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
