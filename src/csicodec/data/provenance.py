"""Strict dataset provenance tracking.

Every CSI dataset carries an explicit :class:`ChannelDomain` tag. Ray-traced,
COST2100-simulated and measured-like data must never be silently mixed, so
:func:`validate_homogeneous_domain` refuses heterogeneous collections while
:func:`merge_with_explicit_labels` keeps a per-sample label instead.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import Enum

import numpy as np


class ChannelDomain(str, Enum):
    """Provenance of a CSI dataset."""

    RAY_TRACED = "ray_traced"
    SIMULATED_COST2100 = "simulated_cost2100"
    MEASURED_LIKE = "measured_like"
    MIXED = "mixed"


class ProvenanceError(ValueError):
    """Raised when datasets of different provenance are mixed without labels."""


@dataclass
class CSIDatasetBundle:
    """Angular-delay CSI split with an explicit provenance tag.

    Args:
        samples: ``(N, 2, n_delay, n_tx)`` real/imaginary angular-delay tensor.
        domain: Provenance tag of the underlying channel data.
        split: Split name (``train``, ``val``, ``test``, ``mobility_120kmh``...).
        seed: Pinned seed used to build the split.
        velocity_kmh: UE speed associated with the split.
        scenario: Source scenario identifier (e.g. ``O1_3p5``).
        channels_sf: Optional complex ``(N, n_subcarriers, n_tx)`` spatial-frequency CSI.
        domain_labels: Per-sample provenance labels, filled automatically.
        metadata: Free-form, JSON-serializable metadata.
    """

    samples: np.ndarray
    domain: ChannelDomain
    split: str
    seed: int
    velocity_kmh: float = 0.0
    scenario: str = ""
    channels_sf: np.ndarray | None = None
    domain_labels: tuple[str, ...] = ()
    metadata: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.domain = ChannelDomain(self.domain)
        self.samples = np.asarray(self.samples)
        if self.samples.ndim != 4 or self.samples.shape[1] != 2:
            raise ProvenanceError(
                f"samples must be (N, 2, n_delay, n_tx), got {tuple(self.samples.shape)}"
            )
        if not self.domain_labels:
            self.domain_labels = (self.domain.value,) * len(self.samples)

    @property
    def n_samples(self) -> int:
        return len(self.samples)

    @property
    def n_tx(self) -> int:
        return int(self.samples.shape[-1])

    @property
    def n_delay(self) -> int:
        return int(self.samples.shape[-2])

    @property
    def complex_channels(self) -> np.ndarray:
        """Complex spatial-frequency CSI ``(N, n_subcarriers, n_tx)``."""
        if self.channels_sf is not None:
            return self.channels_sf
        from csicodec.data.preprocessing import angular_delay_to_spatial_freq

        n_sc = int(self.metadata.get("n_subcarriers", self.n_delay))
        return angular_delay_to_spatial_freq(self.samples, n_subcarriers=n_sc)

    def subset(self, n_samples: int) -> CSIDatasetBundle:
        """Return a deterministic prefix subset (used by smoke tests and demos)."""
        n = min(n_samples, self.n_samples)
        return CSIDatasetBundle(
            samples=self.samples[:n].copy(),
            domain=self.domain,
            split=self.split,
            seed=self.seed,
            velocity_kmh=self.velocity_kmh,
            scenario=self.scenario,
            channels_sf=None if self.channels_sf is None else self.channels_sf[:n].copy(),
            domain_labels=self.domain_labels[:n],
            metadata=dict(self.metadata),
        )

    def __len__(self) -> int:
        return self.n_samples


def validate_homogeneous_domain(bundles: Sequence[CSIDatasetBundle]) -> ChannelDomain:
    """Return the shared domain, raising :class:`ProvenanceError` if it is mixed."""
    if not bundles:
        raise ProvenanceError("Cannot validate an empty bundle collection.")
    domains = {bundle.domain for bundle in bundles}
    if len(domains) > 1:
        names = ", ".join(sorted(d.value for d in domains))
        raise ProvenanceError(
            "Refusing to mix datasets with different provenance unlabeled "
            f"({names}). Use merge_with_explicit_labels() to keep per-sample tags."
        )
    return next(iter(domains))


def merge_with_explicit_labels(bundles: Sequence[CSIDatasetBundle]) -> CSIDatasetBundle:
    """Concatenate bundles while keeping a per-sample provenance label."""
    if not bundles:
        raise ProvenanceError("Cannot merge an empty bundle collection.")
    samples = np.concatenate([bundle.samples for bundle in bundles], axis=0)
    labels = tuple(label for bundle in bundles for label in bundle.domain_labels)
    domains = {bundle.domain for bundle in bundles}
    merged_domain = next(iter(domains)) if len(domains) == 1 else ChannelDomain.MIXED

    channels_sf = None
    if all(bundle.channels_sf is not None for bundle in bundles):
        channels_sf = np.concatenate([bundle.channels_sf for bundle in bundles], axis=0)

    return CSIDatasetBundle(
        samples=samples,
        domain=merged_domain,
        split="merged",
        seed=bundles[0].seed,
        scenario=bundles[0].scenario,
        channels_sf=channels_sf,
        domain_labels=labels,
        metadata={"merged_from": [bundle.split for bundle in bundles]},
    )
