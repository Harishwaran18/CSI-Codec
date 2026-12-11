"""Command-line interface for CSI codec training, evaluation and export."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from csicodec import __version__
from csicodec.api import PRESETS, CSICodec, available_presets
from csicodec.data.cost2100 import Cost2100Config, load_cost2100
from csicodec.data.deepmimo import DeepMIMOConfig, build_deepmimo_suite
from csicodec.data.export import export_csi_splits_npz
from csicodec.data.preprocessing import destandardize, ri_to_complex, standardize, standardize_with
from csicodec.eval.metrics import cosine_similarity, nmse_db
from csicodec.eval.pareto import pareto_frontier, plot_pareto_frontier
from csicodec.eval.shift import evaluate_shift, mobility_degradation
from csicodec.models.csinet import verify_csinet_gate
from csicodec.sim.downlink import LinkConfig, evaluate_downlink_link
from csicodec.train import TrainConfig, train_codec

DEFAULT_BENCHMARK_PRESETS = (
    "type2-nr",
    "csinet-8bit",
    "crnet-8bit",
    "transnet-8bit",
    "vae-4bit",
    "vae-8bit",
    "vae-16bit",
)


def _normalize_with(samples: np.ndarray, metadata: dict) -> np.ndarray:
    return standardize_with(samples, metadata)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="csicodec", description=__doc__)
    parser.add_argument("--version", action="version", version=f"csicodec {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("info", help="List codec presets and version information.")

    bench = sub.add_parser("benchmark", help="Regenerate the overhead/throughput benchmark.")
    bench.add_argument("--n-tx", type=int, default=32)
    bench.add_argument("--n-subcarriers", type=int, default=64)
    bench.add_argument("--n-delay", type=int, default=32)
    bench.add_argument("--n-train", type=int, default=128)
    bench.add_argument("--n-val", type=int, default=32)
    bench.add_argument("--n-test", type=int, default=32)
    bench.add_argument("--snr-db", type=float, default=10.0)
    bench.add_argument("--seed", type=int, default=42)
    bench.add_argument("--presets", nargs="+", default=list(DEFAULT_BENCHMARK_PRESETS))
    bench.add_argument(
        "--train-epochs",
        type=int,
        default=10,
        help="QAT epochs per neural preset (0 keeps the reference initialisation).",
    )
    bench.add_argument("--out-dir", type=Path, default=Path("artifacts"))
    bench.add_argument("--write-markdown", action="store_true", help="Rewrite BENCHMARK.md.")

    verify = sub.add_parser("verify-csinet", help="Check the Phase 4 CsiNet reproduction gate.")
    verify.add_argument("--scenario", choices=("indoor", "outdoor"), default="indoor")
    verify.add_argument("--ratio", default="1/16", help="Compression ratio, e.g. 1/16.")
    verify.add_argument("--cosine", type=float, default=None, help="Reported cosine similarity.")
    verify.add_argument("--tolerance", type=float, default=0.02)
    verify.add_argument("--checkpoint", type=Path, default=None)
    verify.add_argument("--data-dir", type=Path, default=Path("data/cost2100"))
    verify.add_argument("--seed", type=int, default=42)

    train = sub.add_parser("train", help="Quantization-aware training of a neural preset.")
    train.add_argument("--preset", default="vae-8bit", choices=sorted(PRESETS))
    train.add_argument("--epochs", type=int, default=5)
    train.add_argument("--batch-size", type=int, default=32)
    train.add_argument("--learning-rate", type=float, default=1e-3)
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--n-tx", type=int, default=32)
    train.add_argument("--n-subcarriers", type=int, default=64)
    train.add_argument("--n-delay", type=int, default=32)
    train.add_argument("--n-train", type=int, default=128)
    train.add_argument("--n-val", type=int, default=32)
    train.add_argument("--out-dir", type=Path, default=Path("checkpoints"))

    evaluate = sub.add_parser("evaluate", help="Zero-shot shift and mobility evaluation.")
    evaluate.add_argument("--preset", default="vae-8bit", choices=sorted(PRESETS))
    evaluate.add_argument("--checkpoint", type=Path, default=None)
    evaluate.add_argument("--n-tx", type=int, default=32)
    evaluate.add_argument("--n-subcarriers", type=int, default=64)
    evaluate.add_argument("--n-delay", type=int, default=32)
    evaluate.add_argument("--n-test", type=int, default=32)
    evaluate.add_argument("--snr-db", type=float, default=10.0)
    evaluate.add_argument("--seed", type=int, default=42)
    evaluate.add_argument("--out", type=Path, default=Path("artifacts/shift_evaluation.json"))

    export = sub.add_parser("export", help="Export a synthetic DeepMIMO-style .npz archive.")
    export.add_argument("--out", type=Path, default=Path("data/deepmimo_demo.npz"))
    export.add_argument("--n-tx", type=int, default=32)
    export.add_argument("--n-subcarriers", type=int, default=64)
    export.add_argument("--n-delay", type=int, default=32)
    export.add_argument("--n-samples", type=int, default=256)
    export.add_argument("--velocity-kmh", type=float, default=0.0)
    export.add_argument("--seed", type=int, default=42)

    onnx = sub.add_parser("export-onnx", help="Export neural encoder and decoder ONNX graphs.")
    onnx.add_argument("--preset", default="vae-8bit", choices=sorted(PRESETS))
    onnx.add_argument("--out", type=Path, required=True)
    onnx.add_argument("--checkpoint", type=Path, default=None)

    return parser


def _cmd_info() -> int:
    print(f"csicodec {__version__}")
    print("\nPresets:")
    for name, description in available_presets().items():
        print(f"  {name:<14} {description}")
    print("\nDocs: https://github.com/Harishwaran18/CSI-Codec")
    return 0


def _type2_spec_bits(codec: CSICodec, samples: np.ndarray) -> float:
    from csicodec.data.preprocessing import angular_delay_to_spatial_freq

    if codec.codebook is None:
        raise RuntimeError("Expected a Type-II codec.")
    h_sf = angular_delay_to_spatial_freq(samples, n_subcarriers=samples.shape[2])
    totals = [codec.codebook.encode_channel(h).bits_total for h in h_sf]
    return float(np.mean(totals))


def _cmd_benchmark(args: argparse.Namespace) -> int:
    cfg = DeepMIMOConfig(
        n_tx=args.n_tx,
        n_subcarriers=args.n_subcarriers,
        n_delay=args.n_delay,
        seed=args.seed,
    )
    bundles, meta = build_deepmimo_suite(
        cfg, n_train=args.n_train, n_val=args.n_val, n_test=args.n_test, seed=args.seed
    )
    _, norm_metadata = standardize(bundles["train"].samples)
    test = _normalize_with(bundles["test"].samples, norm_metadata)
    raw_test = destandardize(test, norm_metadata)
    h_true = ri_to_complex(raw_test)

    link_cfg = LinkConfig(snr_db=args.snr_db)
    perfect = evaluate_downlink_link(h_true, h_true, cfg=link_cfg)
    rows: list[dict[str, Any]] = [
        {
            "name": "Perfect CSI",
            "bits_per_report": 0.0,
            "nmse_db": 0.0,
            "cosine": 1.0,
            "spectral_efficiency_bps_hz": perfect.spectral_efficiency_bps_hz,
            "throughput_retained_percent": 100.0,
            "cqi": perfect.cqi,
        }
    ]

    trained_codecs: dict[str, CSICodec] = {}
    for preset in args.presets:
        codec = CSICodec.load(preset, img_height=cfg.n_delay, img_width=cfg.n_tx, seed=args.seed)
        if not codec.is_type2 and args.train_epochs > 0:
            history = train_codec(
                codec, bundles, TrainConfig(epochs=args.train_epochs, seed=args.seed)
            )
            print(f"[train] {preset}: final loss {history.train_loss[-1]:.5f}")
        bitstream, bits_per_report = codec.compress_bits(test)
        reconstruction = np.clip(codec.decompress_bits(bitstream, shape=test.shape), 0.0, 1.0)
        raw_reconstruction = destandardize(reconstruction, norm_metadata)
        link = evaluate_downlink_link(h_true, ri_to_complex(raw_reconstruction), cfg=link_cfg)
        row = {
            "name": preset,
            "bits_per_report": float(bits_per_report),
            "nmse_db": nmse_db(raw_test, raw_reconstruction),
            "cosine": cosine_similarity(raw_test, raw_reconstruction),
            "spectral_efficiency_bps_hz": link.spectral_efficiency_bps_hz,
            "throughput_retained_percent": (
                100.0 * link.spectral_efficiency_bps_hz / perfect.spectral_efficiency_bps_hz
                if perfect.spectral_efficiency_bps_hz
                else 0.0
            ),
            "cqi": link.cqi,
        }
        if codec.is_type2:
            row["spec_bits_per_report"] = _type2_spec_bits(codec, test)
        trained_codecs[preset] = codec
        rows.append(row)

    mobility = {}
    for preset in ("csinet-8bit", "vae-8bit"):
        if preset not in args.presets:
            continue
        mobility_codec = trained_codecs.get(preset)
        if mobility_codec is None:
            mobility_codec = CSICodec.load(
                preset, img_height=cfg.n_delay, img_width=cfg.n_tx, seed=args.seed
            )
        shift = evaluate_shift(mobility_codec, bundles, reference_split="test", snr_db=args.snr_db)
        mobility[preset] = {
            "results": shift,
            "degradation_percent": mobility_degradation(shift, reference="test"),
        }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "config": {
            "n_tx": cfg.n_tx,
            "n_subcarriers": cfg.n_subcarriers,
            "n_delay": cfg.n_delay,
            "seed": args.seed,
            "snr_db": args.snr_db,
            "n_test": args.n_test,
            "train_epochs": args.train_epochs,
        },
        "provenance": meta["domains"],
        "results": rows,
        "mobility": mobility,
    }
    (args.out_dir / "benchmark.json").write_text(json.dumps(payload, indent=2) + "\n")

    frontier_input = [row for row in rows if row["bits_per_report"] > 0]
    if frontier_input:
        plot_pareto_frontier(frontier_input, args.out_dir / "pareto_frontier.png")

    if args.write_markdown:
        (Path("BENCHMARK.md")).write_text(_benchmark_markdown(payload))

    header = f"{'codec':<14}{'bits/report':>12}{'NMSE (dB)':>12}{'cosine':>10}{'SE':>8}"
    print(header + f"{'retained':>10}")
    for row in rows:
        print(
            f"{row['name']:<14}{row['bits_per_report']:>12.1f}{row['nmse_db']:>12.2f}"
            f"{row['cosine']:>10.3f}{row['spectral_efficiency_bps_hz']:>8.2f}"
            f"{row['throughput_retained_percent']:>9.1f}%"
        )
    frontier = pareto_frontier(frontier_input)
    print("\nPareto frontier:", ", ".join(point["name"] for point in frontier) or "n/a")
    print(f"Artifacts written to {args.out_dir}/")
    return 0


def _benchmark_markdown(payload: dict) -> str:
    config = payload["config"]
    lines = [
        "# BENCHMARK.md — Overhead, Cosine Similarity, and End-to-End Throughput",
        "",
        "> **Regeneration rule:** every number below is produced by",
        "> `csicodec benchmark --write-markdown` on the checked-out commit.",
        "> Nothing here is hand-edited.",
        "",
        "## Provenance",
        "",
        f"- Channel source: deterministic DeepMIMO-style angular-delay generator "
        f"(`ray_traced`), `n_tx={config['n_tx']}`, "
        f"`n_subcarriers={config['n_subcarriers']}`, `n_delay={config['n_delay']}`.",
        f"- Split: `test` ({config['n_test']} samples), normalisation fitted on `train` only.",
        f"- Seed `{config['seed']}`, SNR `{config['snr_db']}` dB, MRT precoding, TS 38.214 TBS.",
        f"- Neural presets trained for `{config['train_epochs']}` QAT epochs on the "
        "`train` split of this run; `type2-nr` is the analytic 3GPP codebook (no training).",
        "- Metrics are computed on the raw angular-delay scale (after undoing the "
        "standardisation) so that the DC offset does not inflate NMSE or cosine similarity.",
        "- `type2-nr` reconstructs a rank-1 precoder, not the channel itself: its NMSE/cosine "
        "are reported for completeness but only its throughput row is comparable.",
        "",
        "## Overhead vs. fidelity vs. throughput",
        "",
        "| Codec | Bits / report | NMSE (dB) | Cosine | Spectral eff. (bps/Hz) "
        "| Throughput retained |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for row in payload["results"]:
        bits = "—" if row["bits_per_report"] <= 0 else f"{row['bits_per_report']:.0f}"
        retained = (
            "100.0%"
            if row["name"] == "Perfect CSI"
            else f"{row['throughput_retained_percent']:.1f}%"
        )
        lines.append(
            f"| {row['name']} | {bits} | {row['nmse_db']:.2f} | {row['cosine']:.3f} | "
            f"{row['spectral_efficiency_bps_hz']:.2f} | {retained} |"
        )

    lines += [
        "",
        "## Mobility breakdown",
        "",
        "Zero-shot evaluation on Doppler-shifted splits; normalisation is fitted on the",
        "static `test` split. Cells show `retained throughput (NMSE dB)`.",
        "",
    ]
    if payload["mobility"]:
        lines += [
            "| Codec | static test | 30 km/h | 60 km/h | 120 km/h | measured-like |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
        for preset, block in payload["mobility"].items():
            results = block["results"]
            static = results.get("test", {})
            cells = [
                f"{static.get('throughput_retained_percent', float('nan')):.1f}% "
                f"({static.get('nmse_db', float('nan')):.2f})"
            ]
            for key in (
                "mobility_30kmh",
                "mobility_60kmh",
                "mobility_120kmh",
                "measured_like",
            ):
                value = results.get(key)
                if value is None:
                    cells.append("—")
                else:
                    cells.append(
                        f"{value['throughput_retained_percent']:.1f}% ({value['nmse_db']:.2f})"
                    )
            lines.append(f"| {preset} | {' | '.join(cells)} |")
    else:
        lines.append("_No mobility presets selected in this run._")

    lines += [
        "",
        "## Phase 4 CsiNet gate",
        "",
        "The gate compares a *trained* CsiNet against Wen et al. (2018). Run:",
        "",
        "```bash",
        "csicodec train --preset csinet-8bit --epochs 50",
        "csicodec verify-csinet --scenario indoor --ratio 1/16 \\",
        "    --checkpoint checkpoints/csinet-8bit.pt",
        "```",
        "",
    ]
    return "\n".join(lines)


def _cmd_verify_csinet(args: argparse.Namespace) -> int:
    cosine = args.cosine
    if args.checkpoint is not None:
        cfg = Cost2100Config(scenario=args.scenario, seed=args.seed)
        bundles, _ = load_cost2100(args.data_dir, cfg=cfg, n_train=32, n_val=8, n_test=32)
        _, metadata = standardize(bundles["train"].samples)
        test = _normalize_with(bundles["test"].samples, metadata)
        codec = CSICodec.load(
            "csinet-8bit",
            img_height=cfg.n_delay,
            img_width=cfg.n_tx,
            seed=args.seed,
            checkpoint=args.checkpoint,
        )
        bitstream, _ = codec.compress_bits(test)
        reconstruction = codec.decompress_bits(bitstream, shape=test.shape)
        cosine = cosine_similarity(test, reconstruction)
        print(f"Measured cosine similarity on {args.data_dir}: {cosine:.4f}")

    if cosine is None:
        print(
            "No --cosine and no --checkpoint supplied. Either report a measured value or "
            "evaluate a trained checkpoint."
        )
        return 2

    result = verify_csinet_gate(args.scenario, args.ratio, cosine, tolerance=args.tolerance)
    print(result)
    return 0 if result.passed else 1


def _cmd_train(args: argparse.Namespace) -> int:
    cfg = DeepMIMOConfig(
        n_tx=args.n_tx,
        n_subcarriers=args.n_subcarriers,
        n_delay=args.n_delay,
        seed=args.seed,
    )
    bundles, _ = build_deepmimo_suite(
        cfg, n_train=args.n_train, n_val=args.n_val, n_test=16, seed=args.seed
    )
    codec = CSICodec.load(args.preset, img_height=cfg.n_delay, img_width=cfg.n_tx, seed=args.seed)
    history = train_codec(
        codec,
        bundles,
        TrainConfig(
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            seed=args.seed,
        ),
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = codec.save(args.out_dir / f"{args.preset}.pt")
    (args.out_dir / f"{args.preset}_history.json").write_text(
        json.dumps(
            {
                "preset": args.preset,
                "epochs": args.epochs,
                "train_loss": history.train_loss,
                "val_loss": history.val_loss,
                "seed": args.seed,
            },
            indent=2,
        )
        + "\n"
    )
    print(f"Final train loss: {history.train_loss[-1]:.6f}")
    if history.val_loss:
        print(f"Final val loss:   {history.val_loss[-1]:.6f}")
    print(f"Checkpoint: {checkpoint}")
    return 0


def _cmd_evaluate(args: argparse.Namespace) -> int:
    cfg = DeepMIMOConfig(
        n_tx=args.n_tx,
        n_subcarriers=args.n_subcarriers,
        n_delay=args.n_delay,
        seed=args.seed,
    )
    bundles, _ = build_deepmimo_suite(cfg, n_test=args.n_test, seed=args.seed)
    codec = CSICodec.load(
        args.preset,
        img_height=cfg.n_delay,
        img_width=cfg.n_tx,
        seed=args.seed,
        checkpoint=args.checkpoint,
    )
    results = evaluate_shift(codec, bundles, reference_split="test", snr_db=args.snr_db)
    degradation = mobility_degradation(results, reference="test")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps({"results": results, "degradation_percent": degradation}, indent=2) + "\n"
    )

    print(f"{'split':<18}{'bits':>8}{'NMSE (dB)':>12}{'retained':>10}{'loss':>8}")
    for name, value in results.items():
        print(
            f"{name:<18}{value['bits_per_sample']:>8.0f}{value['nmse_db']:>12.2f}"
            f"{value['throughput_retained_percent']:>9.1f}%{degradation[name]:>7.1f}%"
        )
    print(f"\nWritten to {args.out}")
    return 0


def _cmd_export(args: argparse.Namespace) -> int:
    cfg = DeepMIMOConfig(
        n_tx=args.n_tx,
        n_subcarriers=args.n_subcarriers,
        n_delay=args.n_delay,
        seed=args.seed,
    )
    from csicodec.data.deepmimo import generate_channels

    channels = generate_channels(
        cfg, args.n_samples, velocity_kmh=args.velocity_kmh, seed=args.seed
    )
    path = export_csi_splits_npz(
        channels,
        args.out,
        scenario=cfg.scenario,
        carrier_hz=cfg.carrier_hz,
        velocity_kmh=args.velocity_kmh,
        n_delay_trunc=cfg.n_delay,
        seed=args.seed,
    )
    print(f"Exported {args.n_samples} ray-traced channels to {path}")
    return 0


def _cmd_export_onnx(args: argparse.Namespace) -> int:
    from csicodec.export.onnx import export_onnx

    try:
        import onnx  # noqa: F401
        import onnxscript  # noqa: F401
    except ImportError:
        print("ONNX export requires csicodec[onnx].", file=sys.stderr)
        return 2
    try:
        encoder, decoder = export_onnx(args.preset, args.out, checkpoint=args.checkpoint)
    except NotImplementedError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print(f"Exported encoder to {encoder} and decoder to {decoder}")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    handlers = {
        "info": lambda _args: _cmd_info(),
        "benchmark": _cmd_benchmark,
        "verify-csinet": _cmd_verify_csinet,
        "train": _cmd_train,
        "evaluate": _cmd_evaluate,
        "export": _cmd_export,
        "export-onnx": _cmd_export_onnx,
    }
    return handlers[args.command](args)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
