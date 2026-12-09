"""Unit tests for 4/8/16-bit STE QAT and exact arithmetic entropy coding."""

import numpy as np
import pytest
import torch

from csicodec.models.quantization import (
    SUPPORTED_BIT_WIDTHS,
    RangeEntropyCoder,
    UniformQATQuantizer,
)


@pytest.mark.parametrize("bit_width", SUPPORTED_BIT_WIDTHS)
def test_range_entropy_coder_exact_roundtrip(bit_width: int) -> None:
    rng = np.random.default_rng(42 + bit_width)
    q_min = -(1 << (bit_width - 1))
    q_max = (1 << (bit_width - 1)) - 1
    # Concentrated distribution mimicking quantized VAE latents
    symbols = np.clip(rng.normal(0.0, max(2.0, q_max * 0.05), size=(8, 64)).round(), q_min, q_max)
    symbols = symbols.astype(np.int32)

    payload = RangeEntropyCoder.compress(symbols, q_min=q_min, q_max=q_max)
    decoded = RangeEntropyCoder.decompress(payload)
    assert np.array_equal(decoded.reshape(symbols.shape), symbols)


@pytest.mark.parametrize("bit_width", SUPPORTED_BIT_WIDTHS)
def test_uniform_qat_ste_gradients(bit_width: int) -> None:
    quantizer = UniformQATQuantizer(bit_width=bit_width)
    x = torch.randn(4, 32, requires_grad=True)
    y = quantizer(x)
    y.sum().backward()
    assert x.grad is not None
    assert torch.isfinite(x.grad).all()
