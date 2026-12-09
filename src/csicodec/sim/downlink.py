"""TS 38.214 downlink link-level simulator: CQI selection, TBS and throughput."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# TS 38.214 Table 5.2.2.1-2 (CQI index -> (Qm, code rate x 1024)).
CQI_TABLE_64QAM: tuple[tuple[int, int], ...] = (
    (2, 120),
    (2, 193),
    (2, 308),
    (2, 449),
    (2, 602),
    (4, 378),
    (4, 434),
    (4, 490),
    (4, 553),
    (4, 616),
    (6, 466),
    (6, 517),
    (6, 567),
    (6, 616),
    (6, 666),
)

# 256-QAM extension used by the simulator (Qm, R). The spectral efficiency is
# always derived as Qm * R / 1024, matching the TS 38.214 definition.
CQI_TABLE_256QAM: tuple[tuple[int, int], ...] = (
    (2, 120),
    (2, 193),
    (2, 308),
    (2, 449),
    (2, 602),
    (4, 378),
    (4, 434),
    (4, 490),
    (4, 553),
    (4, 616),
    (4, 658),
    (6, 466),
    (6, 517),
    (6, 567),
    (8, 738),
)

CQI_TABLES = {"64qam": CQI_TABLE_64QAM, "256qam": CQI_TABLE_256QAM}
#: Link-adaptation gap: extra SINR needed on top of the Shannon bound for BLER 0.1.
SHANNON_GAP_DB = 1.5


@dataclass(frozen=True)
class LinkConfig:
    """Link-level simulation parameters."""

    snr_db: float = 10.0
    bandwidth_mhz: float = 20.0
    n_prb: int = 52
    n_symbols_per_slot: int = 12
    n_dmrs_re_per_prb: int = 12
    n_layers: int = 1
    cqi_table: str = "64qam"
    seed: int = 0

    def __post_init__(self) -> None:
        if self.cqi_table not in CQI_TABLES:
            raise ValueError(f"cqi_table must be one of {sorted(CQI_TABLES)}.")


@dataclass
class LinkResult:
    """Outcome of a single link-level evaluation."""

    spectral_efficiency_bps_hz: float
    throughput_mbps: float
    bler_violation_rate: float
    mean_sinr_db: float
    cqi: int
    modulation_order: int
    code_rate_x1024: int
    tbs_bits: int
    throughput_retained: float = 1.0
    extra: dict = field(default_factory=dict)


def cqi_spectral_efficiency(cqi: int, table: str = "64qam") -> float:
    """Spectral efficiency ``Qm * R / 1024`` of a CQI index (1..15)."""
    if not 1 <= cqi <= 15:
        raise ValueError("cqi must be in 1..15.")
    qm, rate = CQI_TABLES[table][cqi - 1]
    return qm * rate / 1024.0


def required_sinr_db(cqi: int, table: str = "64qam") -> float:
    """SINR required to sustain a CQI at target BLER 0.1 (Shannon + gap model)."""
    efficiency = cqi_spectral_efficiency(cqi, table)
    return 10.0 * np.log10(2.0**efficiency - 1.0) + SHANNON_GAP_DB


def sinr_to_cqi(sinr_db: float, table: str = "64qam") -> int:
    """Select the highest CQI whose required SINR is met."""
    selected = 1
    for cqi in range(1, 16):
        if sinr_db >= required_sinr_db(cqi, table):
            selected = cqi
        else:
            break
    return selected


def compute_tbs(
    n_prb: int,
    n_symbols_per_slot: int = 12,
    n_dmrs_re_per_prb: int = 12,
    modulation_order: int = 2,
    code_rate_x1024: int = 193,
    n_layers: int = 1,
) -> int:
    """Transport block size per TS 38.214 Clause 5.1.3.2."""
    if n_prb <= 0 or n_symbols_per_slot <= 0 or modulation_order <= 0:
        raise ValueError("n_prb, n_symbols_per_slot and modulation_order must be positive.")

    n_re = n_prb * (n_symbols_per_slot * 12 - n_dmrs_re_per_prb)
    n_info = int(n_re * modulation_order * code_rate_x1024 / 1024.0 * n_layers)
    n_info = max(n_info, 1)

    if n_info <= 3824:
        n = max(3, int(np.floor(np.log2(n_info))) - 6)
        quantized = max(24, (n_info // (1 << n)) * (1 << n))
        return 8 * (quantized // 8)

    n = int(np.floor(np.log2(n_info - 24))) - 5
    quantized = (1 << n) * round((n_info - 24) / (1 << n))
    if code_rate_x1024 <= 256:
        n_c = int(np.ceil((quantized + 24) / 3816))
        return 8 * n_c * int(np.ceil((quantized + 24) / (8 * n_c))) - 24
    return 8 * int(np.ceil((quantized + 24) / 8)) - 24


def _mrt_precoder(channels: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(channels, axis=-1, keepdims=True)
    return channels / np.maximum(norms, 1e-12)


def evaluate_downlink_link(
    h_true: np.ndarray,
    h_hat: np.ndarray,
    cfg: LinkConfig | None = None,
) -> LinkResult:
    """Evaluate reconstructed CSI with MRT precoding against the true channel.

    The post-precoding gain is the squared cosine between ``h_hat`` and
    ``h_true`` per subcarrier, so a perfect report yields ``SINR = snr_db`` and
    zero BLER violations by construction.
    """
    cfg = LinkConfig() if cfg is None else cfg
    h_true = np.asarray(h_true, dtype=np.complex128)
    h_hat = np.asarray(h_hat, dtype=np.complex128)
    if h_true.shape != h_hat.shape:
        raise ValueError(f"Shape mismatch: h_true {h_true.shape} vs h_hat {h_hat.shape}.")
    if h_true.ndim == 2:
        h_true = h_true[None, ...]
        h_hat = h_hat[None, ...]

    true_power = np.sum(np.abs(h_true) ** 2, axis=-1)
    hat_power = np.sum(np.abs(h_hat) ** 2, axis=-1)
    inner = np.sum(h_true * np.conj(h_hat), axis=-1)
    # Squared generalized cosine per subcarrier: scale-free, so taps with almost no
    # energy (empty delay taps) do not bias the mean SINR towards zero.
    denom = true_power * hat_power
    gain = np.where(denom > 0.0, np.abs(inner) ** 2 / np.where(denom > 0.0, denom, 1.0), 1.0)
    gain = np.clip(gain, 1e-6, 1.0)

    sinr_linear = 10.0 ** (cfg.snr_db / 10.0) * gain
    mean_sinr_db = float(10.0 * np.log10(np.mean(sinr_linear)))

    cqi = sinr_to_cqi(mean_sinr_db, cfg.cqi_table)
    modulation_order, code_rate = CQI_TABLES[cfg.cqi_table][cqi - 1]
    efficiency = cqi_spectral_efficiency(cqi, cfg.cqi_table)
    tbs = compute_tbs(
        n_prb=cfg.n_prb,
        n_symbols_per_slot=cfg.n_symbols_per_slot,
        n_dmrs_re_per_prb=cfg.n_dmrs_re_per_prb,
        modulation_order=modulation_order,
        code_rate_x1024=code_rate,
        n_layers=cfg.n_layers,
    )

    per_subcarrier_db = 10.0 * np.log10(sinr_linear)
    threshold = required_sinr_db(cqi, cfg.cqi_table)
    violations = float(np.mean(per_subcarrier_db < threshold - 1e-9))

    return LinkResult(
        spectral_efficiency_bps_hz=efficiency,
        throughput_mbps=efficiency * cfg.bandwidth_mhz,
        bler_violation_rate=violations,
        mean_sinr_db=mean_sinr_db,
        cqi=cqi,
        modulation_order=modulation_order,
        code_rate_x1024=code_rate,
        tbs_bits=int(tbs),
        extra={"snr_db": cfg.snr_db, "n_subcarriers": int(h_true.shape[-2])},
    )


def throughput_retained(
    h_true: np.ndarray, h_hat: np.ndarray, cfg: LinkConfig | None = None
) -> float:
    """Spectral efficiency retained relative to perfect CSI, in percent."""
    cfg = LinkConfig() if cfg is None else cfg
    perfect = evaluate_downlink_link(h_true, h_true, cfg=cfg)
    reconstructed = evaluate_downlink_link(h_true, h_hat, cfg=cfg)
    if perfect.spectral_efficiency_bps_hz <= 0.0:
        return 0.0
    return 100.0 * reconstructed.spectral_efficiency_bps_hz / perfect.spectral_efficiency_bps_hz
