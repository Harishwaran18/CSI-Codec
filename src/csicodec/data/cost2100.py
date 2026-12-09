"""COST2100 CSI loader used by the Phase 4 CsiNet reproduction gate.

COST2100 is distributed as ``.mat`` archives of spatial-frequency CSI. This
module loads an ``.npz``/``.mat`` export when one is available locally and
otherwise falls back to a deterministic COST2100-style synthetic generator so
that the reproduction gate can run offline. The fallback is always labelled in
``bundle.metadata["synthetic"]`` -- it never masquerades as real COST2100 data.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from csicodec.data.deepmimo import DeepMIMOConfig, generate_channels
from csicodec.data.preprocessing import spatial_freq_to_angular_delay
from csicodec.data.provenance import ChannelDomain, CSIDatasetBundle

SCENARIO_PRESETS = {
    "indoor": {"carrier_hz": 5.3e9, "angular_spread_deg": 18.0, "n_paths": 6},
    "outdoor": {"carrier_hz": 300e6, "angular_spread_deg": 8.0, "n_paths": 10},
}


@dataclass(frozen=True)
class Cost2100Config:
    """Scenario parameters of a COST2100 split."""

    scenario: str = "indoor"
    n_tx: int = 32
    n_subcarriers: int = 32
    n_delay: int = 32
    seed: int = 42

    def __post_init__(self) -> None:
        if self.scenario not in SCENARIO_PRESETS:
            raise ValueError(f"scenario must be one of {sorted(SCENARIO_PRESETS)}.")


def _channels(cfg: Cost2100Config, n_samples: int, seed: int) -> np.ndarray:
    preset = SCENARIO_PRESETS[cfg.scenario]
    gen_cfg = DeepMIMOConfig(
        n_tx=cfg.n_tx,
        n_subcarriers=cfg.n_subcarriers,
        n_delay=cfg.n_delay,
        n_paths=int(preset["n_paths"]),
        carrier_hz=preset["carrier_hz"],
        scenario=f"COST2100_{cfg.scenario}",
        seed=seed,
        angular_spread_deg=preset["angular_spread_deg"],
    )
    return generate_channels(gen_cfg, n_samples, seed=seed)


def load_cost2100(
    data_dir: str | Path | None = None,
    cfg: Cost2100Config | None = None,
    n_train: int = 200,
    n_val: int = 50,
    n_test: int = 50,
) -> tuple[dict[str, CSIDatasetBundle], dict]:
    """Load COST2100 splits, falling back to a deterministic offline generator."""
    cfg = Cost2100Config() if cfg is None else cfg
    bundles: dict[str, CSIDatasetBundle] = {}
    synthetic = True

    if data_dir is not None:
        path = Path(data_dir)
        if path.exists():
            archive = np.load(path, allow_pickle=False) if path.is_file() else None
            if archive is not None and "train_ad" in archive:
                synthetic = False
                for split in ("train", "val", "test"):
                    key = f"{split}_ad"
                    if key in archive:
                        bundles[split] = CSIDatasetBundle(
                            samples=archive[key].astype(np.float32),
                            domain=ChannelDomain.SIMULATED_COST2100,
                            split=split,
                            seed=cfg.seed,
                            scenario=cfg.scenario,
                            metadata={"source": str(path), "synthetic": False},
                        )

    if not bundles:
        for split, n, offset in (("train", n_train, 1), ("val", n_val, 2), ("test", n_test, 3)):
            channels = _channels(cfg, n, seed=cfg.seed + offset)
            bundles[split] = CSIDatasetBundle(
                samples=spatial_freq_to_angular_delay(channels, n_delay=cfg.n_delay),
                domain=ChannelDomain.SIMULATED_COST2100,
                split=split,
                seed=cfg.seed + offset,
                scenario=cfg.scenario,
                channels_sf=channels,
                metadata={
                    "synthetic": True,
                    "n_subcarriers": cfg.n_subcarriers,
                    "carrier_hz": SCENARIO_PRESETS[cfg.scenario]["carrier_hz"],
                },
            )

    metadata = {
        "scenario": cfg.scenario,
        "seed": cfg.seed,
        "synthetic": synthetic,
        "n_tx": cfg.n_tx,
        "n_subcarriers": cfg.n_subcarriers,
    }
    return bundles, metadata
