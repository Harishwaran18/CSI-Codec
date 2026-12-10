"""csi-codec: reproducible neural CSI-feedback compression for 5G NR massive MIMO.

Public entry point::

    from csicodec import CSICodec
    codec = CSICodec.load("vae-8bit")
    bits, bits_per_sample = codec.compress_bits(h_ang_delay)
    h_hat = codec.decompress_bits(bits, shape=h_ang_delay.shape)
"""

from __future__ import annotations

from csicodec.api import PRESETS, CodecError, CSICodec
from csicodec.data.provenance import (
    ChannelDomain,
    CSIDatasetBundle,
    ProvenanceError,
    merge_with_explicit_labels,
    validate_homogeneous_domain,
)
from csicodec.models.quantization import SUPPORTED_BIT_WIDTHS, RangeEntropyCoder

__version__ = "0.2.0"

__all__ = [
    "PRESETS",
    "CSICodec",
    "ChannelDomain",
    "CSIDatasetBundle",
    "CodecError",
    "ProvenanceError",
    "RangeEntropyCoder",
    "SUPPORTED_BIT_WIDTHS",
    "__version__",
    "merge_with_explicit_labels",
    "validate_homogeneous_domain",
]
