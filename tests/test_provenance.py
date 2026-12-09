"""Unit tests for strict dataset provenance isolation."""

import numpy as np
import pytest

from csicodec.data.provenance import (
    ChannelDomain,
    CSIDatasetBundle,
    ProvenanceError,
    merge_with_explicit_labels,
    validate_homogeneous_domain,
)


def test_refuses_unlabeled_mixed_domains() -> None:
    sim = CSIDatasetBundle(
        samples=np.zeros((4, 2, 32, 32), dtype=np.float32),
        domain=ChannelDomain.RAY_TRACED,
        split="test",
        seed=42,
    )
    meas = CSIDatasetBundle(
        samples=np.ones((4, 2, 32, 32), dtype=np.float32),
        domain=ChannelDomain.MEASURED_LIKE,
        split="measured_like",
        seed=42,
    )
    with pytest.raises(ProvenanceError):
        validate_homogeneous_domain([sim, meas])


def test_explicit_labeled_merge_preserves_provenance() -> None:
    sim = CSIDatasetBundle(
        samples=np.zeros((3, 2, 32, 32), dtype=np.float32),
        domain=ChannelDomain.RAY_TRACED,
        split="test",
        seed=42,
    )
    meas = CSIDatasetBundle(
        samples=np.ones((2, 2, 32, 32), dtype=np.float32),
        domain=ChannelDomain.MEASURED_LIKE,
        split="measured_like",
        seed=42,
    )
    merged = merge_with_explicit_labels([sim, meas])
    assert merged.domain_labels == (
        "ray_traced",
        "ray_traced",
        "ray_traced",
        "measured_like",
        "measured_like",
    )
