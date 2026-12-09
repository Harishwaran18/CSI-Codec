"""Overhead-throughput Pareto frontier helpers."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path


def pareto_frontier(points: Iterable[Mapping[str, float]]) -> list[dict]:
    """Return the non-dominated points (minimise bits, maximise throughput retained).

    Each point must expose ``bits_per_report`` and ``throughput_retained_percent``.
    """
    candidates = [
        dict(point)
        for point in points
        if "bits_per_report" in point and "throughput_retained_percent" in point
    ]
    frontier: list[dict] = []

    def _order(point: dict) -> tuple[float, float]:
        return (point["bits_per_report"], -point["throughput_retained_percent"])

    for candidate in sorted(candidates, key=_order):
        dominated = any(
            other["bits_per_report"] <= candidate["bits_per_report"]
            and other["throughput_retained_percent"] >= candidate["throughput_retained_percent"]
            and (
                other["bits_per_report"] < candidate["bits_per_report"]
                or other["throughput_retained_percent"] > candidate["throughput_retained_percent"]
            )
            for other in candidates
        )
        if not dominated:
            frontier.append(candidate)
    return frontier


def frontier_markdown(points: Sequence[Mapping[str, float]]) -> str:
    """Markdown table of a Pareto frontier."""
    lines = [
        "| Codec | Bits / report | Throughput retained (%) |",
        "| :--- | :---: | :---: |",
    ]
    for point in points:
        lines.append(
            f"| {point.get('name', 'unknown')} | {point['bits_per_report']:.0f} | "
            f"{point['throughput_retained_percent']:.1f} |"
        )
    return "\n".join(lines)


def plot_pareto_frontier(
    points: Sequence[Mapping[str, float]], out_path: str | Path, title: str | None = None
) -> Path:
    """Render the overhead-throughput Pareto frontier as a PNG figure."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise RuntimeError(
            "matplotlib is required for plotting (pip install 'csicodec[viz]')"
        ) from exc

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7.0, 4.5), dpi=160)
    for point in points:
        ax.scatter(
            point["bits_per_report"],
            point["throughput_retained_percent"],
            s=48,
            zorder=3,
        )
        ax.annotate(
            str(point.get("name", "")),
            (point["bits_per_report"], point["throughput_retained_percent"]),
            textcoords="offset points",
            xytext=(6, 5),
            fontsize=7,
        )

    frontier = pareto_frontier(points)
    if frontier:
        ax.plot(
            [p["bits_per_report"] for p in frontier],
            [p["throughput_retained_percent"] for p in frontier],
            linestyle="--",
            linewidth=1.0,
            color="tab:red",
            label="Pareto frontier",
            zorder=2,
        )
    ax.set_xscale("log")
    ax.set_xlabel("Feedback overhead (bits per report)")
    ax.set_ylabel("Throughput retained vs perfect CSI (%)")
    ax.set_title(title or "csi-codec overhead-throughput frontier")
    ax.grid(True, which="both", linestyle=":", alpha=0.4)
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out
