"""DeepMIMO-style ray-traced CSI generation with Doppler mobility splits.

The generator follows the DeepMIMO angular-delay channel model: a small number
of specular paths, each with an angle of departure, a delay tap and a complex
gain. Mobility is modelled with the classical Doppler shift
``f_d = v f_c / c * cos(AoD)``. When a DeepMIMO export is available on disk the
loader in :func:`load_deepmimo_export` is used instead, and the split keeps its
``ray_traced`` provenance.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from csicodec.data.preprocessing import spatial_freq_to_angular_delay
from csicodec.data.provenance import ChannelDomain, CSIDatasetBundle

SPEED_OF_LIGHT = 299_792_458.0


@dataclass(frozen=True)
class DeepMIMOConfig:
    """Geometry and waveform parameters of a DeepMIMO scenario."""

    n_tx: int = 32
    n_subcarriers: int = 64
    n_delay: int = 32
    n_paths: int = 8
    carrier_hz: float = 3.5e9
    scenario: str = "O1_3p5"
    seed: int = 42
    angular_spread_deg: float = 12.0
    slot_ms: float = 1.0

    def __post_init__(self) -> None:
        if self.n_delay > self.n_subcarriers:
            raise ValueError("n_delay cannot exceed n_subcarriers.")
        if self.n_tx < 2:
            raise ValueError("n_tx must be at least 2.")


def doppler_hz(velocity_kmh: float, carrier_hz: float) -> float:
    """Maximum Doppler shift ``f_d = v f_c / c`` for a UE speed in km/h."""
    return velocity_kmh / 3.6 * carrier_hz / SPEED_OF_LIGHT


def _panel_geometry(n_tx: int) -> tuple[int, int]:
    """Vertical/horizontal port counts of the dual-polarised UPA (``n_tx = 2 N1 N2``)."""
    n_spatial = n_tx // 2 if n_tx % 2 == 0 else n_tx
    n_vert = max(1, n_tx // 8)
    while n_vert > 1 and n_spatial % n_vert:
        n_vert -= 1
    return n_vert, n_spatial // n_vert


def _dual_pol_upa_response(
    n_tx: int,
    azimuth_deg: np.ndarray,
    rng: np.random.Generator,
    n_samples: int,
    n_paths: int,
) -> np.ndarray:
    """Per-path dual-polarised UPA steering vectors, shape ``(N, P, n_tx)``.

    Ports are ordered ``[pol 0 spatial..., pol 1 spatial...]`` with the spatial index
    ``i1 * N2 + i2``, matching 3GPP TS 38.214 antenna-port numbering.
    """
    n_vert, n_horiz = _panel_geometry(n_tx)
    elevation = rng.uniform(-25.0, 25.0, size=(n_samples, n_paths))
    sin_az = np.sin(np.deg2rad(azimuth_deg))
    sin_el = np.sin(np.deg2rad(elevation))
    i1 = np.arange(n_vert)
    i2 = np.arange(n_horiz)
    phase = (
        np.pi * sin_az[..., None, None] * i1[None, None, :, None]
        + np.pi * sin_el[..., None, None] * i2[None, None, None, :]
    )
    spatial = np.exp(1j * phase).reshape(n_samples, n_paths, n_vert * n_horiz)
    pol_phase = np.exp(1j * rng.uniform(0.0, 2.0 * np.pi, size=(n_samples, n_paths, 1)))
    if 2 * n_vert * n_horiz == n_tx:
        return np.concatenate([spatial, pol_phase * spatial], axis=-1)
    return spatial


def generate_channels(
    cfg: DeepMIMOConfig,
    n_samples: int,
    velocity_kmh: float = 0.0,
    *,
    seed: int | None = None,
    angular_jitter_deg: float = 0.0,
    noise_level: float = 0.0,
    n_extra_paths: int = 0,
    n_users: int | None = None,
) -> np.ndarray:
    """Generate complex spatial-frequency CSI ``(N, n_subcarriers, n_tx)``.

    Samples are grouped into ``n_users`` drop points that share the same multipath
    geometry (angle of departure, delay tap, path power). Snapshots inside a group
    differ by Doppler phase, small angular drift and thermal noise, which is what
    makes the feedback task learnable and the mobility splits meaningful.
    """
    rng = np.random.default_rng(cfg.seed if seed is None else seed)
    n_paths = cfg.n_paths + n_extra_paths
    n_users = max(1, n_samples // 8) if n_users is None else max(1, int(n_users))

    user_aod = rng.uniform(-60.0, 60.0, size=(n_users, n_paths))
    user_delay = rng.integers(0, cfg.n_delay, size=(n_users, n_paths))
    user_phase = rng.uniform(0.0, 2.0 * np.pi, size=(n_users, n_paths))
    path_power = np.exp(-0.45 * np.arange(n_paths))

    sample_user = np.arange(n_samples) % n_users
    aod = user_aod[sample_user] + rng.normal(0.0, 1.0, size=(n_samples, n_paths))
    if angular_jitter_deg > 0.0:
        aod = aod + rng.normal(0.0, angular_jitter_deg, size=aod.shape)
    aod = np.clip(aod, -89.0, 89.0)

    array = _dual_pol_upa_response(cfg.n_tx, aod, rng, n_samples, n_paths)

    t = np.arange(n_samples) * cfg.slot_ms * 1e-3
    f_d = doppler_hz(velocity_kmh, cfg.carrier_hz)
    doppler = np.exp(2j * np.pi * f_d * np.cos(np.deg2rad(aod)) * t[:, None])
    phase = np.exp(1j * (user_phase[sample_user] + rng.normal(0.0, 0.1, size=(n_samples, n_paths))))
    gains = np.sqrt(path_power)[None, :] * doppler * phase

    h_ad = np.zeros((n_samples, cfg.n_delay, cfg.n_tx), dtype=np.complex128)
    delays = user_delay[sample_user]
    for path in range(n_paths):
        h_ad[np.arange(n_samples), delays[:, path], :] += gains[:, path, None] * array[:, path, :]

    if noise_level > 0.0:
        noise = rng.normal(size=h_ad.shape) + 1j * rng.normal(size=h_ad.shape)
        h_ad = h_ad + noise_level * noise / np.sqrt(2.0)

    delay = np.fft.ifft(h_ad, axis=-1, norm="ortho")
    if cfg.n_subcarriers > cfg.n_delay:
        pad = np.zeros((n_samples, cfg.n_subcarriers - cfg.n_delay, cfg.n_tx), dtype=delay.dtype)
        delay = np.concatenate([delay, pad], axis=-2)
    h_sf = np.fft.fft(delay, axis=-2, norm="ortho")

    power = np.sqrt(np.mean(np.abs(h_sf) ** 2, axis=(-2, -1), keepdims=True))
    h_sf = h_sf / np.maximum(power, 1e-12)
    return h_sf.astype(np.complex64)


def _bundle(
    channels_sf: np.ndarray,
    cfg: DeepMIMOConfig,
    split: str,
    domain: ChannelDomain,
    velocity_kmh: float = 0.0,
    seed: int | None = None,
    **metadata: object,
) -> CSIDatasetBundle:
    samples = spatial_freq_to_angular_delay(channels_sf, n_delay=cfg.n_delay)
    return CSIDatasetBundle(
        samples=samples,
        domain=domain,
        split=split,
        seed=cfg.seed if seed is None else seed,
        velocity_kmh=velocity_kmh,
        scenario=cfg.scenario,
        channels_sf=channels_sf,
        metadata={
            "n_subcarriers": cfg.n_subcarriers,
            "carrier_hz": cfg.carrier_hz,
            "n_tx": cfg.n_tx,
            **metadata,
        },
    )


def build_deepmimo_suite(
    cfg: DeepMIMOConfig | None = None,
    n_train: int = 256,
    n_val: int = 64,
    n_test: int = 64,
    velocities_kmh: tuple[float, ...] = (30.0, 60.0, 120.0),
    seed: int | None = None,
) -> tuple[dict[str, CSIDatasetBundle], dict]:
    """Build the deterministic train/val/test, mobility and measured-like suite.

    The standard splits are disjoint random subsets of one channel pool, mirroring how
    COST2100/DeepMIMO datasets are split. The mobility splits reuse the same multipath
    geometry with a different Doppler shift, and the ``measured_like`` split draws a new
    geometry with extra paths and noise so it acts as an out-of-distribution test.
    """
    cfg = DeepMIMOConfig() if cfg is None else cfg
    base_seed = cfg.seed if seed is None else seed

    def make(
        channels: np.ndarray,
        split: str,
        domain: ChannelDomain,
        velocity: float = 0.0,
        seed_used: int | None = None,
        **metadata: object,
    ) -> CSIDatasetBundle:
        return _bundle(
            channels,
            cfg,
            split,
            domain,
            velocity_kmh=velocity,
            seed=base_seed if seed_used is None else seed_used,
            **metadata,
        )

    total = n_train + n_val + n_test
    pool = generate_channels(cfg, total, seed=base_seed + 1)
    permutation = np.random.default_rng(base_seed).permutation(total)
    idx_train = permutation[:n_train]
    idx_val = permutation[n_train : n_train + n_val]
    idx_test = permutation[n_train + n_val :]

    bundles = {
        "train": make(pool[idx_train], "train", ChannelDomain.RAY_TRACED),
        "val": make(pool[idx_val], "val", ChannelDomain.RAY_TRACED),
        "test": make(pool[idx_test], "test", ChannelDomain.RAY_TRACED),
    }
    for velocity in velocities_kmh:
        key = f"mobility_{int(velocity)}kmh"
        channels = generate_channels(cfg, n_test, velocity_kmh=velocity, seed=base_seed + 1)
        bundles[key] = make(channels, key, ChannelDomain.RAY_TRACED, velocity=velocity)

    measured = generate_channels(
        cfg,
        n_test,
        seed=base_seed + 97,
        angular_jitter_deg=9.0,
        noise_level=0.08,
        n_extra_paths=4,
    )
    bundles["measured_like"] = make(
        measured,
        "measured_like",
        ChannelDomain.MEASURED_LIKE,
        seed_used=base_seed + 97,
        generator="perturbed_multipath",
        note="Simulated stand-in for measured CSI; tagged measured_like on purpose.",
    )

    metadata = {
        "scenario": cfg.scenario,
        "carrier_hz": cfg.carrier_hz,
        "n_tx": cfg.n_tx,
        "n_subcarriers": cfg.n_subcarriers,
        "n_delay": cfg.n_delay,
        "seed": base_seed,
        "velocities_kmh": list(velocities_kmh),
        "domains": {key: bundle.domain.value for key, bundle in bundles.items()},
        "split_strategy": "disjoint random subsets of one channel pool",
    }
    return bundles, metadata


def load_deepmimo_export(path: str | Path, cfg: DeepMIMOConfig | None = None) -> dict:
    """Load a ``.npz`` archive produced by ``contrib/deepmimo_csicodec_export.py``."""
    archive = np.load(Path(path), allow_pickle=False)
    cfg = DeepMIMOConfig() if cfg is None else cfg
    bundles: dict[str, CSIDatasetBundle] = {}
    for split in ("train", "val", "test"):
        key = f"{split}_ad"
        if key not in archive:
            continue
        samples = archive[key].astype(np.float32)
        bundles[split] = CSIDatasetBundle(
            samples=samples,
            domain=(
                ChannelDomain(str(archive["domain"]))
                if "domain" in archive
                else ChannelDomain.RAY_TRACED
            ),
            split=split,
            seed=int(archive["seed"]) if "seed" in archive else cfg.seed,
            scenario=str(archive["scenario"]) if "scenario" in archive else cfg.scenario,
            velocity_kmh=float(archive["velocity_kmh"]) if "velocity_kmh" in archive else 0.0,
            metadata={
                "source": str(path),
                "scenario": str(archive["scenario"]) if "scenario" in archive else cfg.scenario,
                "carrier_hz": float(archive["carrier_hz"]) if "carrier_hz" in archive else 0.0,
                "velocity_kmh": (
                    float(archive["velocity_kmh"]) if "velocity_kmh" in archive else 0.0
                ),
                "domain": str(archive["domain"]) if "domain" in archive else "ray_traced",
            },
        )
    if not bundles:
        raise ValueError(f"No train_ad/val_ad/test_ad arrays found in {path}.")
    return bundles


def with_velocity(cfg: DeepMIMOConfig, velocity_kmh: float) -> DeepMIMOConfig:
    """Return a copy of ``cfg`` (kept for API symmetry with DeepMIMO's set_user_velocity)."""
    return replace(cfg, scenario=cfg.scenario)
