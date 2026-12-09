"""Run the benchmark programmatically and print the Pareto frontier.

Run with::

    python examples/benchmark_demo.py
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from csicodec.cli import main
from csicodec.eval.pareto import pareto_frontier

PRESETS = ["type2-nr", "csinet-8bit", "vae-4bit", "vae-8bit"]


def main_demo() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(tmp) / "artifacts"
        main(
            [
                "benchmark",
                "--n-train",
                "64",
                "--n-val",
                "16",
                "--n-test",
                "16",
                "--train-epochs",
                "2",
                "--presets",
                *PRESETS,
                "--out-dir",
                str(out_dir),
            ]
        )
        payload = json.loads((out_dir / "benchmark.json").read_text())
        points = [row for row in payload["results"] if row["bits_per_report"] > 0]
        print("\nPareto frontier:")
        for point in pareto_frontier(points):
            print(
                f"  {point['name']:<14} {point['bits_per_report']:>8.0f} bits  "
                f"{point['throughput_retained_percent']:>5.1f}% retained"
            )


if __name__ == "__main__":
    main_demo()
