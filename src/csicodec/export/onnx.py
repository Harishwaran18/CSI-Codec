"""Export the continuous neural encoder and decoder as separate ONNX graphs."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from typing import cast

import torch
from torch import Tensor, nn
from torch.nn.utils import parametrize

from csicodec.api import CSICodec, NeuralCodecModule


class _Encoder(nn.Module):
    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, csi: Tensor) -> Tensor:
        return cast(NeuralCodecModule, self.model).encode(csi)


class _Decoder(nn.Module):
    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, latent: Tensor) -> Tensor:
        return cast(NeuralCodecModule, self.model).decode(latent).clamp(0.0, 1.0)


def export_onnx(
    preset: str,
    out_dir: str | Path,
    *,
    checkpoint: str | Path | None = None,
) -> tuple[Path, Path]:
    """Export two float32 graphs with a variable batch size and fixed 32×32 CSI.

    The graphs are equivalent to the neural codec's continuous encode/decode
    methods. They do not quantize latents or read/write CSIC2 bitstreams.
    """
    # Loading a preset seeds PyTorch internally; restore the caller's CPU RNG state.
    with torch.random.fork_rng(devices=[]):
        codec = CSICodec.load(preset, checkpoint=checkpoint)
    model = codec.model
    if not isinstance(model, nn.Module):
        raise NotImplementedError(f"Preset {preset!r} is not a neural codec.")

    # Bake spectral normalization into the fixed evaluation weights.
    for module in list(model.modules()):
        if parametrize.is_parametrized(module, "weight"):
            parametrize.remove_parametrizations(module, "weight", leave_parametrized=True)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    encoder, decoder = _Encoder(model).eval(), _Decoder(model).eval()
    example = torch.zeros((2, 2, codec.img_height, codec.img_width), dtype=torch.float32)

    # Stage both graphs first so a failed export does not leave half a pair.
    # Enable gradient tracing so MultiheadAttention takes its portable path
    # rather than the fused inference operator unsupported by the ONNX tracer.
    with TemporaryDirectory(dir=out) as stage, torch.enable_grad():
        staged = Path(stage)
        for wrapper, value, infile, outfile, filename in (
            (encoder, example, "csi", "latent", "encoder.onnx"),
            (decoder, encoder(example).detach(), "latent", "csi", "decoder.onnx"),
        ):
            torch.onnx.export(
                wrapper,
                (value,),
                str(staged / filename),
                input_names=[infile],
                output_names=[outfile],
                dynamic_shapes=({0: torch.export.Dim("batch", min=1)},),
                opset_version=18,
                dynamo=True,
                external_data=False,
            )
        paths = (out / "encoder.onnx", out / "decoder.onnx")
        for path in paths:
            (staged / path.name).replace(path)
    return paths
