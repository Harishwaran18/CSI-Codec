"""Public ``CSICodec`` API: preset loading, bitstream compression and decoding."""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, cast

import numpy as np
import torch

from csicodec.codebooks.type2_nr import TypeIICodebook, TypeIIConfig, TypeIIReport
from csicodec.data.preprocessing import angular_delay_to_spatial_freq, spatial_freq_to_angular_delay
from csicodec.models.crnet import CRNet
from csicodec.models.csinet import CsiNet
from csicodec.models.quantization import (
    SUPPORTED_BIT_WIDTHS,
    RangeEntropyCoder,
    UniformQATQuantizer,
)
from csicodec.models.transnet import TransNet
from csicodec.models.vae import MobilityRobustVAE

_MAGIC = b"CSIC2"
_HEADER = struct.Struct("<5sI")
_LENGTH = struct.Struct("<I")


class CodecError(RuntimeError):
    """Raised for invalid presets, tensors or bitstreams."""


class NeuralCodecModule(Protocol):
    """Structural type shared by the CsiNet, CRNet and VAE codecs."""

    def encode(self, x: torch.Tensor) -> torch.Tensor: ...

    def decode(self, z: torch.Tensor) -> torch.Tensor: ...

    def to(self, *args: Any, **kwargs: Any) -> Any: ...

    def eval(self) -> Any: ...

    def train(self, mode: bool = True) -> Any: ...

    def parameters(self) -> Any: ...

    def state_dict(self) -> dict[str, Any]: ...

    def load_state_dict(self, state_dict: Any, strict: bool = True) -> Any: ...


@dataclass(frozen=True)
class CodecSpec:
    """Static description of a built-in codec preset."""

    name: str
    kind: str
    model: str | None
    bit_width: int
    latent_dim: int | None = None
    description: str = ""


PRESETS: dict[str, CodecSpec] = {
    "vae-4bit": CodecSpec(
        "vae-4bit", "neural", "vae", 4, description="Mobility-robust VAE, 4-bit QAT"
    ),
    "vae-8bit": CodecSpec(
        "vae-8bit", "neural", "vae", 8, description="Mobility-robust VAE, 8-bit QAT"
    ),
    "vae-16bit": CodecSpec(
        "vae-16bit", "neural", "vae", 16, description="Mobility-robust VAE, 16-bit QAT"
    ),
    "csinet-8bit": CodecSpec(
        "csinet-8bit", "neural", "csinet", 8, 128, description="CsiNet baseline, 8-bit QAT"
    ),
    "crnet-8bit": CodecSpec(
        "crnet-8bit", "neural", "crnet", 8, 128, description="CRNet baseline, 8-bit QAT"
    ),
    "transnet-8bit": CodecSpec(
        "transnet-8bit", "neural", "transnet", 8, 128, description="TransNet baseline, 8-bit QAT"
    ),
    "type2-nr": CodecSpec(
        "type2-nr", "type2", None, 0, description="TS 38.214 Type-II codebook (L=4, 8-PSK)"
    ),
}


def _factor_upa(n_ports: int) -> tuple[int, int]:
    half = n_ports // 2
    n1 = max(1, int(round(np.sqrt(half))))
    while n1 > 1 and half % n1:
        n1 -= 1
    return n1, half // n1


class CSICodec:
    """Quantized neural (or 3GPP Type-II) CSI feedback codec.

    Args:
        name: Preset name (see :data:`PRESETS`).
        model: Optional ``torch.nn.Module`` implementing ``encode``/``decode``.
        bit_width: Quantization width for neural presets.
        img_height: Angular-delay height of the expected input.
        img_width: Angular-delay width (number of ``P_CSI-RS`` ports for Type-II).
        seed: Seed used to initialise the (deterministic) random weights.
        device: Torch device string.
    """

    def __init__(
        self,
        name: str,
        model: NeuralCodecModule | None,
        bit_width: int,
        img_height: int = 32,
        img_width: int = 32,
        seed: int = 42,
        device: str = "cpu",
        codebook: TypeIICodebook | None = None,
    ) -> None:
        self.name = name
        self.model = model
        self.bit_width = bit_width
        self.img_height = img_height
        self.img_width = img_width
        self.seed = seed
        self.device = torch.device(device)
        self.codebook = codebook
        self.quantizer = UniformQATQuantizer(bit_width) if model is not None else None
        if self.model is not None:
            self.model.to(self.device)
            self.model.eval()

    # ------------------------------------------------------------------ loading
    @classmethod
    def load(
        cls,
        name: str,
        img_height: int = 32,
        img_width: int = 32,
        seed: int = 42,
        device: str = "cpu",
        checkpoint: str | Path | None = None,
    ) -> CSICodec:
        """Build a preset codec with deterministic weights (no downloads)."""
        if name not in PRESETS:
            raise CodecError(f"Unknown preset '{name}'. Available: {sorted(PRESETS)}")
        spec = PRESETS[name]

        if spec.kind == "type2":
            n1, n2 = _factor_upa(img_width)
            codec = cls(
                name=name,
                model=None,
                bit_width=0,
                img_height=img_height,
                img_width=img_width,
                seed=seed,
                device=device,
                codebook=TypeIICodebook(
                    TypeIIConfig(n1=n1, n2=n2, o1=4, o2=4, num_beams_l=4, n_psk=8)
                ),
            )
        else:
            torch.manual_seed(seed)
            model: NeuralCodecModule
            if spec.model == "vae":
                model = MobilityRobustVAE(img_height=img_height, img_width=img_width)
            elif spec.model == "csinet":
                model = CsiNet(
                    latent_dim=spec.latent_dim or 128,
                    img_height=img_height,
                    img_width=img_width,
                )
            elif spec.model == "transnet":
                model = TransNet(
                    latent_dim=spec.latent_dim or 128,
                    img_height=img_height,
                    img_width=img_width,
                )
            elif spec.model == "crnet":
                model = CRNet(
                    latent_dim=spec.latent_dim or 128,
                    img_height=img_height,
                    img_width=img_width,
                )
            else:  # pragma: no cover - guarded by PRESETS
                raise CodecError(f"Unsupported model '{spec.model}'.")
            codec = cls(
                name=name,
                model=cast(NeuralCodecModule, model),
                bit_width=spec.bit_width,
                img_height=img_height,
                img_width=img_width,
                seed=seed,
                device=device,
            )

        if checkpoint is not None:
            codec.load_state_dict(checkpoint)
        return codec

    @property
    def is_type2(self) -> bool:
        return self.codebook is not None

    @property
    def description(self) -> str:
        return PRESETS[self.name].description

    # ---------------------------------------------------------------- primitives
    def _check_input(self, x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float32)
        if arr.ndim != 4 or arr.shape[1] != 2:
            raise CodecError(f"Expected (batch, 2, n_delay, n_tx) CSI, got {arr.shape}.")
        if arr.shape[2:] != (self.img_height, self.img_width):
            raise CodecError(
                f"Codec '{self.name}' expects {self.img_height}x{self.img_width} inputs, "
                f"got {arr.shape[2]}x{arr.shape[3]}."
            )
        return arr

    def encode(self, x: np.ndarray) -> np.ndarray:
        """Return the continuous latent for a batch of CSI tensors."""
        if self.model is None:
            raise CodecError("encode() is only available for neural presets.")
        arr = self._check_input(x)
        with torch.no_grad():
            latent = self.model.encode(torch.from_numpy(arr).to(self.device))
        return latent.cpu().numpy()

    def decode(self, latent: np.ndarray) -> np.ndarray:
        """Reconstruct CSI from continuous latents."""
        if self.model is None or self.quantizer is None:
            raise CodecError("decode() is only available for neural presets.")
        z = torch.from_numpy(np.asarray(latent, dtype=np.float32)).to(self.device)
        with torch.no_grad():
            out = self.model.decode(z)
        return np.clip(out.cpu().numpy(), 0.0, 1.0).astype(np.float32)

    # ------------------------------------------------------------------ bitstream
    @staticmethod
    def _pack(header: dict, payload: bytes) -> bytes:
        encoded = json.dumps(header, sort_keys=True).encode("utf-8")
        return _HEADER.pack(_MAGIC, len(encoded)) + encoded + payload

    @staticmethod
    def _unpack(bitstream: bytes) -> tuple[dict, bytes]:
        if len(bitstream) < _HEADER.size:
            raise CodecError("Bitstream shorter than its header.")
        magic, json_length = _HEADER.unpack(bitstream[: _HEADER.size])
        if magic != _MAGIC:
            raise CodecError("Not a csicodec bitstream (bad magic).")
        start = _HEADER.size
        try:
            header = json.loads(bitstream[start : start + json_length].decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise CodecError("Corrupt csicodec header.") from exc
        return header, bitstream[start + json_length :]

    def compress_bits(self, x: np.ndarray) -> tuple[bytes, float]:
        """Compress CSI into a self-describing bitstream.

        Returns:
            ``(bitstream, bits_per_sample)``. ``bits_per_sample`` is the feedback
            payload size in bits per CSI report: it counts the quantized latent /
            PMI fields only and excludes the fixed container header (preset name,
            tensor shape, seed), which a real system configures via RRC signalling.
        """
        arr = self._check_input(x)
        if self.is_type2:
            header, payload = self._compress_type2(arr)
        else:
            header, payload = self._compress_neural(arr)
        return self._pack(header, payload), 8.0 * len(payload) / arr.shape[0]

    def decompress_bits(self, bitstream: bytes, shape: tuple[int, ...] | None = None) -> np.ndarray:
        """Decompress a bitstream back into a CSI tensor."""
        header, payload = self._unpack(bitstream)
        try:
            expected = tuple(header["input_shape"])
            if shape is not None and tuple(shape) != expected:
                raise CodecError(f"Shape mismatch: bitstream holds {expected}, got {tuple(shape)}.")
            if header["kind"] == "type2":
                return self._decompress_type2(header, payload)
            return self._decompress_neural(header, payload)
        except CodecError:
            raise
        except (KeyError, ValueError, RuntimeError) as exc:
            raise CodecError(f"Corrupt csicodec payload: {exc}") from exc

    compress = compress_bits
    decompress = decompress_bits

    def _compress_neural(self, arr: np.ndarray) -> tuple[dict, bytes]:
        assert self.model is not None and self.quantizer is not None
        with torch.no_grad():
            latent = self.model.encode(torch.from_numpy(arr).to(self.device))
            quantized = self.quantizer.quantize(latent).to(torch.int32)
        levels = self.quantizer.levels
        symbols = quantized.cpu().numpy().ravel().astype(np.int32)
        payload = RangeEntropyCoder.compress(symbols, q_min=-levels, q_max=levels)
        header = {
            "preset": self.name,
            "kind": "neural",
            "bit_width": self.bit_width,
            "latent_shape": list(latent.shape),
            "input_shape": list(arr.shape),
            "seed": self.seed,
        }
        return header, payload

    def _decompress_neural(self, header: dict, payload: bytes) -> np.ndarray:
        assert self.model is not None and self.quantizer is not None
        symbols = RangeEntropyCoder.decompress(payload).reshape(header["latent_shape"])
        quantized = torch.from_numpy(symbols.astype(np.float32)).to(self.device)
        with torch.no_grad():
            latent = self.quantizer.dequantize(quantized)
            out = self.model.decode(latent)
        return np.clip(out.cpu().numpy(), 0.0, 1.0).astype(np.float32)

    def _compress_type2(self, arr: np.ndarray) -> tuple[dict, bytes]:
        assert self.codebook is not None
        h_sf = angular_delay_to_spatial_freq(arr, n_subcarriers=arr.shape[2])
        if h_sf.shape[-1] != self.codebook.config.n_ports:
            raise CodecError(
                "Type-II codebook expects "
                f"{self.codebook.config.n_ports} ports, got {h_sf.shape[-1]}."
            )
        cfg = self.codebook.config
        payload = bytearray()
        subband_size = 0
        for sample in h_sf:
            report = self.codebook.encode_channel(sample)
            packed = self.codebook.pack_report(report, include_header=False)
            subband_size = report.subband_size
            payload += _LENGTH.pack(len(packed)) + packed
        header = {
            "preset": self.name,
            "kind": "type2",
            "bit_width": 0,
            "input_shape": list(arr.shape),
            "n_subcarriers": int(h_sf.shape[1]),
            "subband_size": int(subband_size),
            "config": {
                "n1": cfg.n1,
                "n2": cfg.n2,
                "o1": cfg.o1,
                "o2": cfg.o2,
                "num_beams_l": cfg.num_beams_l,
                "n_psk": cfg.n_psk,
                "n_subbands": cfg.n_subbands,
                "subband_amplitude": cfg.subband_amplitude,
                "rank": cfg.rank,
            },
            "seed": self.seed,
        }
        return header, bytes(payload)

    def _decompress_type2(self, header: dict, payload: bytes) -> np.ndarray:
        assert self.codebook is not None
        config = dict(header["config"])
        config.setdefault("rank", 1)
        cfg = TypeIIConfig(**config)
        n_subcarriers = int(header["n_subcarriers"])
        subband_size = int(header["subband_size"])
        reports: list[TypeIIReport] = []
        offset = 0
        while offset < len(payload):
            (length,) = _LENGTH.unpack(payload[offset : offset + _LENGTH.size])
            offset += _LENGTH.size
            fields = payload[offset : offset + length]
            reports.append(TypeIICodebook._unpack_fields(fields, cfg, n_subcarriers, subband_size))
            offset += length

        reconstructions = []
        for report in reports:
            precoder = self.codebook.decode_precoder(report, n_subcarriers=n_subcarriers)
            reconstructions.append(precoder.sum(axis=1))
        h_sf = np.stack(reconstructions, axis=0)
        return spatial_freq_to_angular_delay(h_sf, n_delay=self.img_height)

    # ------------------------------------------------------------- persistence
    def load_state_dict(self, path: str | Path) -> CSICodec:
        """Load trained weights saved by :meth:`save`."""
        if self.model is None:
            raise CodecError("Type-II codec has no trainable weights to load.")
        payload = torch.load(Path(path), map_location="cpu", weights_only=True)
        state = payload.get("state_dict", payload) if isinstance(payload, dict) else payload
        self.model.load_state_dict(state)
        self.model.to(self.device).eval()
        return self

    def save(self, path: str | Path) -> Path:
        """Save the codec weights and configuration."""
        if self.model is None:
            raise CodecError("Type-II codec has no trainable weights to save.")
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "preset": self.name,
                "bit_width": self.bit_width,
                "img_height": self.img_height,
                "img_width": self.img_width,
                "seed": self.seed,
                "state_dict": self.model.state_dict(),
            },
            out,
        )
        return out

    def describe(self) -> dict:
        return {
            "name": self.name,
            "kind": PRESETS[self.name].kind,
            "description": self.description,
            "bit_width": self.bit_width,
            "input_shape": [self.img_height, self.img_width],
            "seed": self.seed,
            "device": str(self.device),
        }

    def __repr__(self) -> str:
        bits = "n/a" if self.is_type2 else f"{self.bit_width}-bit"
        return (
            f"CSICodec(name='{self.name}', quantization={bits}, "
            f"input={self.img_height}x{self.img_width})"
        )


def available_presets() -> dict[str, str]:
    """Mapping of preset name to human-readable description."""
    return {name: spec.description for name, spec in PRESETS.items()}


__all__ = [
    "PRESETS",
    "SUPPORTED_BIT_WIDTHS",
    "CSICodec",
    "CodecError",
    "CodecSpec",
    "available_presets",
]
