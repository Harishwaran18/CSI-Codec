"""3GPP TS 38.214 Clause 5.2.2.2.3 Type-II codebook reference implementation.

Dual-polarised UPA with ``P_CSI-RS = 2 N_1 N_2`` ports, oversampled 2D DFT beam
grid ``(N_1 O_1) x (N_2 O_2)``, ``L`` shared spatial beams (``2L`` coefficients
per subband), 3-bit wideband amplitude ``p^(1)``, 1-bit subband amplitude
``p^(2)``, 4/8-PSK phase, the ``i_1,7`` non-zero bitmap, and bit-exact PMI
packing so the reported overhead is a real serialized size.

Rank 2 uses per-layer beam selection and per-layer coefficient quantization;
each layer is encoded greedily against the channel residual left by the
previous layer.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field

import numpy as np

WIDEBAND_AMP_LEVELS_3BIT: np.ndarray = np.array(
    [
        1.0,
        1.0 / np.sqrt(2.0),
        0.5,
        1.0 / (2.0 * np.sqrt(2.0)),
        0.25,
        1.0 / (4.0 * np.sqrt(2.0)),
        0.125,
        0.0,
    ]
)
SUBBAND_AMP_LEVELS_1BIT: np.ndarray = np.array([1.0, 0.5])

_PACK_MAGIC = b"T2PMI"
_PACK_VERSION = 2
_PACK_HEADER = struct.Struct("<5sBBBBBBBBBBII")
_PACK_HEADER_V1 = struct.Struct("<5sBBBBBBBBBII")


class _BitPacker:
    """Minimal MSB-first bit packer for PMI fields."""

    __slots__ = ("_bits",)

    def __init__(self) -> None:
        self._bits: list[int] = []

    def write(self, value: int, width: int) -> None:
        for shift in range(width - 1, -1, -1):
            self._bits.append((int(value) >> shift) & 1)

    def tobytes(self) -> bytes:
        bits = self._bits + [0] * ((-len(self._bits)) % 8)
        return bytes(int("".join(map(str, bits[i : i + 8])), 2) for i in range(0, len(bits), 8))


class _BitUnpacker:
    """Minimal MSB-first bit unpacker mirroring :class:`_BitPacker`."""

    __slots__ = ("_data", "_position", "_n_bits")

    def __init__(self, data: bytes) -> None:
        self._data = data
        self._position = 0
        self._n_bits = len(data) * 8

    def read(self, width: int) -> int:
        value = 0
        for _ in range(width):
            bit = 0
            if self._position < self._n_bits:
                bit = (self._data[self._position >> 3] >> (7 - (self._position & 7))) & 1
            self._position += 1
            value = (value << 1) | bit
        return value


@dataclass(frozen=True)
class TypeIIConfig:
    """Antenna geometry and reporting configuration."""

    n1: int = 4
    n2: int = 4
    o1: int = 4
    o2: int = 4
    num_beams_l: int = 4
    n_psk: int = 8
    n_subbands: int = 8
    subband_amplitude: bool = True
    rank: int = 1

    def __post_init__(self) -> None:
        if self.num_beams_l not in (2, 3, 4):
            raise ValueError("num_beams_l must be 2, 3 or 4 (TS 38.214).")
        if self.n_psk not in (4, 8):
            raise ValueError("n_psk must be 4 or 8 (QPSK / 8-PSK).")
        if self.n_subbands < 1:
            raise ValueError("n_subbands must be >= 1.")
        if self.rank not in (1, 2):
            raise ValueError("rank must be 1 or 2 (TS 38.214 Type-II).")

    @property
    def n_layers(self) -> int:
        """Number of transmission layers; alias of :attr:`rank`."""
        return self.rank

    @property
    def n_ports(self) -> int:
        return 2 * self.n1 * self.n2

    @property
    def n_beams(self) -> int:
        return self.n1 * self.o1 * self.n2 * self.o2

    @property
    def phase_bits(self) -> int:
        return int(np.log2(self.n_psk))

    @property
    def n_coefficients(self) -> int:
        return 2 * self.num_beams_l


@dataclass
class LayerReport:
    """Quantized PMI fields of a single transmission layer."""

    beam_indices: list[tuple[int, int]]
    wideband_indices: np.ndarray
    subband_indices: np.ndarray
    phase_indices: np.ndarray
    strongest_index: int
    nonzero_mask: np.ndarray
    bits_part1: int
    bits_part2: int

    def summary(self) -> dict:
        return {
            "beam_indices": [list(map(int, pair)) for pair in self.beam_indices],
            "strongest_index": int(self.strongest_index),
            "n_nonzero": int(self.nonzero_mask.sum()),
            "bits_part1": int(self.bits_part1),
            "bits_part2": int(self.bits_part2),
        }


@dataclass
class TypeIIReport:
    """Quantized Type-II PMI report with exact bit accounting.

    ``layers[0]`` is the layer-0 report. The scalar fields below delegate to it
    so rank-1 call sites keep working unchanged.
    """

    config: TypeIIConfig
    layers: tuple[LayerReport, ...]
    n_subcarriers: int
    subband_size: int = field(default=1)

    @property
    def rank(self) -> int:
        return len(self.layers)

    @property
    def n_layers(self) -> int:
        """Number of reported layers; alias of :attr:`rank`."""
        return self.rank

    @property
    def beam_indices(self) -> list[tuple[int, int]]:
        return self.layers[0].beam_indices

    @property
    def wideband_indices(self) -> np.ndarray:
        return self.layers[0].wideband_indices

    @property
    def subband_indices(self) -> np.ndarray:
        return self.layers[0].subband_indices

    @property
    def phase_indices(self) -> np.ndarray:
        return self.layers[0].phase_indices

    @property
    def strongest_index(self) -> int:
        return self.layers[0].strongest_index

    @property
    def nonzero_mask(self) -> np.ndarray:
        return self.layers[0].nonzero_mask

    @property
    def wideband_amplitudes(self) -> np.ndarray:
        return WIDEBAND_AMP_LEVELS_3BIT[self.wideband_indices]

    @property
    def subband_amplitudes(self) -> np.ndarray:
        return SUBBAND_AMP_LEVELS_1BIT[self.subband_indices]

    @property
    def phases(self) -> np.ndarray:
        return self.phase_indices * (2.0 * np.pi / self.config.n_psk)

    @property
    def bits_part1(self) -> int:
        return sum(layer.bits_part1 for layer in self.layers)

    @property
    def bits_part2(self) -> int:
        return sum(layer.bits_part2 for layer in self.layers)

    @property
    def bits_total(self) -> int:
        return self.bits_part1 + self.bits_part2

    @property
    def bits_per_subband(self) -> float:
        return self.bits_part2 / max(1, self.config.n_subbands)

    def summary(self) -> dict:
        return {
            "rank": int(self.rank),
            "layers": [layer.summary() for layer in self.layers],
            "beam_indices": [list(map(int, pair)) for pair in self.beam_indices],
            "strongest_index": int(self.strongest_index),
            "n_nonzero": int(self.nonzero_mask.sum()),
            "bits_part1": int(self.bits_part1),
            "bits_part2": int(self.bits_part2),
            "bits_total": int(self.bits_total),
            "n_subcarriers": int(self.n_subcarriers),
        }


class TypeIICodebook:
    """Type-II linear-combination codebook encoder/decoder."""

    def __init__(self, config: TypeIIConfig | None = None) -> None:
        self.config = TypeIIConfig() if config is None else config
        self._beams = self._build_beam_grid()

    # ------------------------------------------------------------------ beams
    def _build_beam_grid(self) -> np.ndarray:
        cfg = self.config
        i1 = np.arange(cfg.n1)
        i2 = np.arange(cfg.n2)
        beam_l = np.arange(cfg.n1 * cfg.o1)[:, None]
        beam_m = np.arange(cfg.n2 * cfg.o2)[:, None]
        vertical = np.exp(2j * np.pi * beam_l * i1[None, :] / (cfg.n1 * cfg.o1)) / np.sqrt(cfg.n1)
        horizontal = np.exp(2j * np.pi * beam_m * i2[None, :] / (cfg.n2 * cfg.o2)) / np.sqrt(cfg.n2)
        grid = vertical[:, None, :, None] * horizontal[None, :, None, :]
        return grid.reshape(cfg.n_beams, cfg.n1 * cfg.n2)

    @property
    def beams(self) -> np.ndarray:
        """``(n_beams, n1*n2)`` unit-norm oversampled DFT beams."""
        return self._beams

    def beam_vector(self, index: tuple[int, int], polarization: int) -> np.ndarray:
        """Full-port beam ``e_p (x) v_{l,m}`` of length ``2 N_1 N_2``."""
        beam_l, beam_m = index
        spatial = self._beams[beam_l * self.config.n2 * self.config.o2 + beam_m]
        vector = np.zeros(self.config.n_ports, dtype=np.complex128)
        start = polarization * self.config.n1 * self.config.n2
        vector[start : start + self.config.n1 * self.config.n2] = spatial
        return vector

    # --------------------------------------------------------------- encoding
    def _split_polarizations(self, h_sf: np.ndarray) -> np.ndarray:
        cfg = self.config
        h = np.asarray(h_sf)
        if h.ndim != 2 or h.shape[-1] != cfg.n_ports:
            raise ValueError(
                f"Expected (n_subcarriers, {cfg.n_ports}) CSI for P_CSI-RS={cfg.n_ports}, "
                f"got {tuple(h.shape)}."
            )
        return h.reshape(h.shape[0], 2, cfg.n1 * cfg.n2)

    @staticmethod
    def _quantize_wideband(values: np.ndarray) -> np.ndarray:
        return np.abs(values[..., None] - WIDEBAND_AMP_LEVELS_3BIT).argmin(axis=-1)

    def _encode_layer(self, h_sf: np.ndarray, n_subbands: int) -> LayerReport:
        """Quantize one layer of ``(n_subcarriers, n_ports)`` CSI."""
        cfg = self.config
        h = self._split_polarizations(h_sf)
        n_sc = h.shape[0]
        subband_size = int(np.ceil(n_sc / n_subbands))

        coeffs = np.einsum("spf,bf->sbp", h, self._beams.conj())
        beam_power = np.mean(np.abs(coeffs) ** 2, axis=(0, 2))
        selected = np.sort(np.argsort(beam_power)[::-1][: cfg.num_beams_l])

        sub_vectors = np.zeros((n_subbands, cfg.n_coefficients), dtype=np.complex128)
        for sb in range(n_subbands):
            lo = sb * subband_size
            hi = min(n_sc, lo + subband_size)
            block = coeffs[lo:hi][:, selected, :]
            sub_vectors[sb] = np.concatenate([block[:, :, 0], block[:, :, 1]], axis=1).mean(axis=0)

        rms = np.sqrt(np.mean(np.abs(sub_vectors) ** 2, axis=0))
        strongest = int(np.argmax(rms))
        scale = max(float(rms[strongest]), 1e-12)
        wideband_indices = self._quantize_wideband(np.clip(rms / scale, 0.0, 1.0))
        wideband_indices[strongest] = 0
        nonzero = wideband_indices > 0
        nonzero[strongest] = True

        subband_indices = np.zeros((n_subbands, cfg.n_coefficients), dtype=np.int64)
        phase_indices = np.zeros((n_subbands, cfg.n_coefficients), dtype=np.int64)
        for k in range(cfg.n_coefficients):
            if not nonzero[k]:
                continue
            if cfg.subband_amplitude and k != strongest:
                ratio = np.abs(sub_vectors[:, k]) / max(float(rms[k]), 1e-12)
                subband_indices[:, k] = np.abs(ratio[..., None] - SUBBAND_AMP_LEVELS_1BIT).argmin(
                    axis=-1
                )
            if k != strongest:
                phase_indices[:, k] = (
                    np.round(np.angle(sub_vectors[:, k]) / (2.0 * np.pi / cfg.n_psk)).astype(
                        np.int64
                    )
                    % cfg.n_psk
                )

        beam_indices = [
            (int(index // (cfg.n2 * cfg.o2)), int(index % (cfg.n2 * cfg.o2))) for index in selected
        ]
        bits_part1, bits_part2 = self._count_bits(nonzero, cfg)
        return LayerReport(
            beam_indices=beam_indices,
            wideband_indices=wideband_indices,
            subband_indices=subband_indices,
            phase_indices=phase_indices,
            strongest_index=strongest,
            nonzero_mask=nonzero,
            bits_part1=bits_part1,
            bits_part2=bits_part2,
        )

    def encode_channel(self, h_sf: np.ndarray, n_subbands: int | None = None) -> TypeIIReport:
        """Quantize a channel realization into a Type-II PMI report."""
        cfg = self.config
        n_sc = np.asarray(h_sf).shape[0]
        n_subbands = cfg.n_subbands if n_subbands is None else int(n_subbands)
        subband_size = int(np.ceil(n_sc / n_subbands))

        layers = [self._encode_layer(h_sf, n_subbands)]
        for _ in range(cfg.rank - 1):
            residual = np.asarray(h_sf, dtype=np.complex128) - self._project(h_sf, layers)
            layers.append(self._encode_layer(residual, n_subbands))

        return TypeIIReport(
            config=cfg,
            layers=tuple(layers),
            n_subcarriers=n_sc,
            subband_size=subband_size,
        )

    def _project(self, h_sf: np.ndarray, layers: list[LayerReport]) -> np.ndarray:
        """Component of ``h_sf`` already explained by the encoded layers."""
        h = np.asarray(h_sf, dtype=np.complex128)
        total = np.zeros_like(h)
        for layer in layers:
            precoder = self._decode_layer(layer, h.shape[0], self._subband_size_for(h.shape[0]))
            total += np.sum(h * precoder.conj(), axis=-1, keepdims=True) * precoder
        return total

    def _subband_size_for(self, n_sc: int) -> int:
        return int(np.ceil(n_sc / self.config.n_subbands))

    @staticmethod
    def _count_bits(nonzero: np.ndarray, cfg: TypeIIConfig) -> tuple[int, int]:
        n_coeff = len(nonzero)
        part1 = (
            int(np.ceil(np.log2(cfg.n1 * cfg.o1)))
            + int(np.ceil(np.log2(cfg.n2 * cfg.o2)))
            + int(np.ceil(np.log2(n_coeff)))
            + max(0, n_coeff - 1)
            + 3 * max(0, n_coeff - 1)
        )
        active = int(nonzero.sum()) - 1
        amp_bits = active if cfg.subband_amplitude else 0
        part2 = cfg.n_subbands * (active * cfg.phase_bits + amp_bits)
        return part1, part2

    # --------------------------------------------------------------- decoding
    def _decode_layer(
        self, layer: LayerReport, n_subcarriers: int, subband_size: int
    ) -> np.ndarray:
        """Rebuild a unit-norm ``(n_subcarriers, n_ports)`` precoder for one layer."""
        cfg = self.config
        beam_matrix = np.zeros((cfg.n_coefficients, cfg.n_ports), dtype=np.complex128)
        for offset, (beam_l, beam_m) in enumerate(layer.beam_indices):
            beam_matrix[offset] = self.beam_vector((beam_l, beam_m), 0)
            beam_matrix[cfg.num_beams_l + offset] = self.beam_vector((beam_l, beam_m), 1)

        wideband = WIDEBAND_AMP_LEVELS_3BIT[layer.wideband_indices]
        subband_amp = SUBBAND_AMP_LEVELS_1BIT[layer.subband_indices]
        phases = layer.phase_indices * (2.0 * np.pi / cfg.n_psk)
        precoder = np.zeros((n_subcarriers, cfg.n_ports), dtype=np.complex128)
        for sc in range(n_subcarriers):
            sb = min(sc // max(1, subband_size), cfg.n_subbands - 1)
            weights = wideband * subband_amp[sb] * np.exp(1j * phases[sb])
            precoder[sc] = weights @ beam_matrix
            norm = np.linalg.norm(precoder[sc])
            if norm < 1e-12:
                precoder[sc] = beam_matrix[0]
                norm = np.linalg.norm(precoder[sc])
            precoder[sc] /= norm
        return precoder

    def decode_precoder(self, report: TypeIIReport, n_subcarriers: int | None = None) -> np.ndarray:
        """Rebuild a ``(n_subcarriers, n_layers, n_ports)`` unit-norm precoder."""
        n_sc = int(n_subcarriers if n_subcarriers is not None else report.n_subcarriers)
        precoder = np.zeros((n_sc, report.rank, self.config.n_ports), dtype=np.complex128)
        for index, layer in enumerate(report.layers):
            precoder[:, index, :] = self._decode_layer(layer, n_sc, report.subband_size)
        return precoder

    def reconstruction(self, h_sf: np.ndarray, n_subbands: int | None = None) -> np.ndarray:
        """Beamformed channel estimate ``(n_subcarriers, n_ports)``."""
        report = self.encode_channel(h_sf, n_subbands=n_subbands)
        precoder = self.decode_precoder(report, n_subcarriers=h_sf.shape[0])
        h = np.asarray(h_sf)
        estimate = np.zeros_like(h, dtype=np.complex128)
        for index in range(report.rank):
            layer = precoder[:, index, :]
            estimate += np.sum(h * layer.conj(), axis=-1, keepdims=True) * layer
        return estimate

    # ------------------------------------------------------------- bit packing
    @staticmethod
    def _pack_layer(packer: _BitPacker, layer: LayerReport, cfg: TypeIIConfig) -> None:
        beam_l_bits = int(np.ceil(np.log2(cfg.n1 * cfg.o1)))
        beam_m_bits = int(np.ceil(np.log2(cfg.n2 * cfg.o2)))
        for beam_l, beam_m in layer.beam_indices:
            packer.write(beam_l, beam_l_bits)
            packer.write(beam_m, beam_m_bits)
        packer.write(layer.strongest_index, int(np.ceil(np.log2(cfg.n_coefficients))))
        for k in range(cfg.n_coefficients):
            if k != layer.strongest_index:
                packer.write(int(layer.nonzero_mask[k]), 1)
        for k in range(cfg.n_coefficients):
            if k == layer.strongest_index or not layer.nonzero_mask[k]:
                continue
            packer.write(int(layer.wideband_indices[k]), 3)
        for sb in range(cfg.n_subbands):
            for k in range(cfg.n_coefficients):
                if k == layer.strongest_index or not layer.nonzero_mask[k]:
                    continue
                if cfg.subband_amplitude:
                    packer.write(int(layer.subband_indices[sb, k]), 1)
                packer.write(int(layer.phase_indices[sb, k]), cfg.phase_bits)

    @staticmethod
    def _pack_fields(report: TypeIIReport) -> bytes:
        """Bit-pack the quantized PMI fields with their TS 38.214 widths."""
        packer = _BitPacker()
        for layer in report.layers:
            TypeIICodebook._pack_layer(packer, layer, report.config)
        return packer.tobytes()

    def pack_report(self, report: TypeIIReport, include_header: bool = True) -> bytes:
        """Serialize a report (optionally with a self-describing header)."""
        fields = self._pack_fields(report)
        if not include_header:
            return fields
        cfg = report.config
        header = _PACK_HEADER.pack(
            _PACK_MAGIC,
            _PACK_VERSION,
            cfg.n1,
            cfg.n2,
            cfg.o1,
            cfg.o2,
            cfg.num_beams_l,
            cfg.n_psk,
            cfg.n_subbands,
            int(cfg.subband_amplitude),
            report.rank,
            report.n_subcarriers,
            report.subband_size,
        )
        return header + fields

    @staticmethod
    def _unpack_layer(unpacker: _BitUnpacker, cfg: TypeIIConfig) -> LayerReport:
        beam_l_bits = int(np.ceil(np.log2(cfg.n1 * cfg.o1)))
        beam_m_bits = int(np.ceil(np.log2(cfg.n2 * cfg.o2)))
        beam_indices = [
            (unpacker.read(beam_l_bits), unpacker.read(beam_m_bits)) for _ in range(cfg.num_beams_l)
        ]
        strongest = unpacker.read(int(np.ceil(np.log2(cfg.n_coefficients))))
        nonzero = np.zeros(cfg.n_coefficients, dtype=bool)
        for k in range(cfg.n_coefficients):
            nonzero[k] = True if k == strongest else bool(unpacker.read(1))
        wideband_indices = np.zeros(cfg.n_coefficients, dtype=np.int64)
        for k in range(cfg.n_coefficients):
            if k == strongest:
                continue
            if nonzero[k]:
                wideband_indices[k] = unpacker.read(3)
        subband_indices = np.zeros((cfg.n_subbands, cfg.n_coefficients), dtype=np.int64)
        phase_indices = np.zeros((cfg.n_subbands, cfg.n_coefficients), dtype=np.int64)
        for sb in range(cfg.n_subbands):
            for k in range(cfg.n_coefficients):
                if k == strongest or not nonzero[k]:
                    continue
                if cfg.subband_amplitude:
                    subband_indices[sb, k] = unpacker.read(1)
                phase_indices[sb, k] = unpacker.read(cfg.phase_bits)

        bits_part1, bits_part2 = TypeIICodebook._count_bits(nonzero, cfg)
        return LayerReport(
            beam_indices=beam_indices,
            wideband_indices=wideband_indices,
            subband_indices=subband_indices,
            phase_indices=phase_indices,
            strongest_index=strongest,
            nonzero_mask=nonzero,
            bits_part1=bits_part1,
            bits_part2=bits_part2,
        )

    @staticmethod
    def _unpack_fields(
        data: bytes,
        cfg: TypeIIConfig,
        n_subcarriers: int,
        subband_size: int,
        rank: int = 1,
    ) -> TypeIIReport:
        unpacker = _BitUnpacker(data)
        layers = tuple(TypeIICodebook._unpack_layer(unpacker, cfg) for _ in range(rank))
        return TypeIIReport(
            config=cfg,
            layers=layers,
            n_subcarriers=n_subcarriers,
            subband_size=subband_size,
        )

    @staticmethod
    def unpack_report(payload: bytes) -> TypeIIReport:
        """Inverse of :meth:`pack_report` (with header)."""
        if len(payload) < _PACK_HEADER_V1.size:
            raise ValueError("PMI payload shorter than its header.")
        magic, version = struct.unpack("<5sB", payload[:6])
        if magic != _PACK_MAGIC:
            raise ValueError("Bad Type-II PMI payload header.")
        if version == 1:
            (
                _,
                _,
                n1,
                n2,
                o1,
                o2,
                num_beams_l,
                n_psk,
                n_subbands,
                subband_amplitude,
                n_subcarriers,
                subband_size,
            ) = _PACK_HEADER_V1.unpack(payload[: _PACK_HEADER_V1.size])
            rank = 1
            offset = _PACK_HEADER_V1.size
        elif version == _PACK_VERSION:
            (
                _,
                _,
                n1,
                n2,
                o1,
                o2,
                num_beams_l,
                n_psk,
                n_subbands,
                subband_amplitude,
                rank,
                n_subcarriers,
                subband_size,
            ) = _PACK_HEADER.unpack(payload[: _PACK_HEADER.size])
            offset = _PACK_HEADER.size
        else:
            raise ValueError(f"Unsupported Type-II PMI payload version {version}.")
        cfg = TypeIIConfig(
            n1=n1,
            n2=n2,
            o1=o1,
            o2=o2,
            num_beams_l=num_beams_l,
            n_psk=n_psk,
            n_subbands=n_subbands,
            subband_amplitude=bool(subband_amplitude),
            rank=rank,
        )
        return TypeIICodebook._unpack_fields(
            payload[offset:], cfg, n_subcarriers, subband_size, rank=rank
        )
