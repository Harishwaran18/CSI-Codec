"""Uniform quantization-aware training (QAT) and exact arithmetic entropy coding.

Two pieces live here:

* :class:`UniformQATQuantizer` -- symmetric uniform quantizer with a
  straight-through estimator, so a network can be trained at 4/8/16 bits.
* :class:`RangeEntropyCoder` -- an order-0 adaptive binary arithmetic coder
  (Witten-Neal-Cleary E1/E2/E3 rescaling) with a PPM-style escape, used to
  serialise quantized latents into an exact bitstream. The payload length is
  therefore the *real* feedback overhead, not an entropy estimate.
"""

from __future__ import annotations

import struct

import numpy as np
import torch
from torch import Tensor, nn

SUPPORTED_BIT_WIDTHS: tuple[int, ...] = (4, 8, 16)

_CODE_BITS = 32
_TOP = (1 << _CODE_BITS) - 1
_QTR = _TOP // 4 + 1
_HALF = 2 * _QTR
_THREE = 3 * _QTR
_MAX_TOTAL = 1 << 14

_MAGIC = b"CSIC1"
_VERSION = 1


def _validate_bit_width(bit_width: int) -> int:
    if bit_width not in SUPPORTED_BIT_WIDTHS:
        raise ValueError(f"bit_width must be one of {SUPPORTED_BIT_WIDTHS}, got {bit_width}.")
    return bit_width


class UniformQATQuantizer(nn.Module):
    """Symmetric uniform quantizer with straight-through gradients.

    Latents are assumed to live in ``[-1, 1]`` (``tanh`` bounded). The forward
    pass returns dequantized values in ``[-1, 1]``; the backward pass is the
    identity, i.e. the classic straight-through estimator.
    """

    def __init__(self, bit_width: int = 8, eps: float = 1e-8) -> None:
        super().__init__()
        self.bit_width = _validate_bit_width(bit_width)
        self.levels = (1 << (self.bit_width - 1)) - 1
        self.eps = eps

    def quantize(self, x: Tensor) -> Tensor:
        """Return integer-valued (float-typed) quantization indices in ``[-levels, levels]``."""
        return torch.round(torch.clamp(x, -1.0, 1.0) * self.levels)

    def dequantize(self, q: Tensor) -> Tensor:
        """Map integer indices back to ``[-1, 1]``."""
        return q / self.levels

    def forward(self, x: Tensor) -> Tensor:
        dequantized = self.dequantize(self.quantize(x))
        return x + (dequantized - x).detach()

    def extra_repr(self) -> str:
        return f"bit_width={self.bit_width}, levels={self.levels}"


class _BitWriter:
    __slots__ = ("_buffer", "_current", "_n_bits")

    def __init__(self) -> None:
        self._buffer = bytearray()
        self._current = 0
        self._n_bits = 0

    def write(self, bit: int) -> None:
        self._current = (self._current << 1) | (bit & 1)
        self._n_bits += 1
        if self._n_bits == 8:
            self._buffer.append(self._current)
            self._current = 0
            self._n_bits = 0

    def tobytes(self) -> bytes:
        if self._n_bits:
            self._buffer.append(self._current << (8 - self._n_bits))
            self._current = 0
            self._n_bits = 0
        return bytes(self._buffer)


class _BitReader:
    __slots__ = ("_data", "_position", "_n_bits")

    def __init__(self, data: bytes) -> None:
        self._data = data
        self._position = 0
        self._n_bits = len(data) * 8

    def read(self) -> int:
        position = self._position
        if position >= self._n_bits:
            return 0
        self._position += 1
        return (self._data[position >> 3] >> (7 - (position & 7))) & 1


class _ArithmeticEncoder:
    __slots__ = ("low", "high", "pending", "_writer")

    def __init__(self) -> None:
        self.low = 0
        self.high = _TOP
        self.pending = 0
        self._writer = _BitWriter()

    def _emit(self, bit: int) -> None:
        self._writer.write(bit)
        for _ in range(self.pending):
            self._writer.write(bit ^ 1)
        self.pending = 0

    def encode(self, cum_low: int, cum_high: int, total: int) -> None:
        span = self.high - self.low + 1
        self.high = self.low + span * cum_high // total - 1
        self.low = self.low + span * cum_low // total
        while True:
            if self.high < _HALF:
                self._emit(0)
            elif self.low >= _HALF:
                self._emit(1)
                self.low -= _HALF
                self.high -= _HALF
            elif self.low >= _QTR and self.high < _THREE:
                self.pending += 1
                self.low -= _QTR
                self.high -= _QTR
            else:
                break
            self.low <<= 1
            self.high = (self.high << 1) | 1

    def finish(self) -> bytes:
        self.pending += 1
        self._emit(0 if self.low < _QTR else 1)
        return self._writer.tobytes()


class _ArithmeticDecoder:
    __slots__ = ("low", "high", "value", "_reader")

    def __init__(self, data: bytes) -> None:
        self._reader = _BitReader(data)
        self.low = 0
        self.high = _TOP
        self.value = 0
        for _ in range(_CODE_BITS):
            self.value = (self.value << 1) | self._reader.read()

    def target(self, total: int) -> int:
        span = self.high - self.low + 1
        return ((self.value - self.low + 1) * total - 1) // span

    def update(self, cum_low: int, cum_high: int, total: int) -> None:
        span = self.high - self.low + 1
        self.high = self.low + span * cum_high // total - 1
        self.low = self.low + span * cum_low // total
        while True:
            if self.high < _HALF:
                pass
            elif self.low >= _HALF:
                self.value -= _HALF
                self.low -= _HALF
                self.high -= _HALF
            elif self.low >= _QTR and self.high < _THREE:
                self.value -= _QTR
                self.low -= _QTR
                self.high -= _QTR
            else:
                break
            self.low <<= 1
            self.high = (self.high << 1) | 1
            self.value = (self.value << 1) | self._reader.read()


class _AdaptiveModel:
    """Order-0 adaptive frequency model with an escape symbol for unseen values."""

    __slots__ = ("q_min", "q_max", "alphabet", "counts")

    def __init__(self, q_min: int, q_max: int) -> None:
        self.q_min = q_min
        self.q_max = q_max
        self.alphabet = q_max - q_min + 1
        self.counts: dict[int, int] = {}

    def _table(self) -> tuple[list[tuple[int, int]], int, int]:
        items = sorted(self.counts.items())
        escape = max(1, len(items))
        return items, escape, escape + sum(count for _, count in items)

    def _observe(self, symbol: int) -> None:
        self.counts[symbol] = self.counts.get(symbol, 0) + 1
        if sum(self.counts.values()) > _MAX_TOTAL:
            self.counts = {key: max(1, value // 2) for key, value in self.counts.items()}

    def encode(self, symbol: int, encoder: _ArithmeticEncoder) -> None:
        items, escape, total = self._table()
        if symbol in self.counts:
            low = escape
            for known, count in items:
                if known == symbol:
                    encoder.encode(low, low + count, total)
                    break
                low += count
        else:
            encoder.encode(0, escape, total)
            rank = symbol - self.q_min
            encoder.encode(rank, rank + 1, self.alphabet)
        self._observe(symbol)

    def decode(self, decoder: _ArithmeticDecoder) -> int:
        items, escape, total = self._table()
        target = decoder.target(total)
        if target < escape:
            decoder.update(0, escape, total)
            rank = decoder.target(self.alphabet)
            decoder.update(rank, rank + 1, self.alphabet)
            symbol = rank + self.q_min
        else:
            low = escape
            symbol = items[-1][0]
            for known, count in items:
                if target < low + count:
                    decoder.update(low, low + count, total)
                    symbol = known
                    break
                low += count
            else:  # pragma: no cover - defensive
                raise ValueError("Corrupt arithmetic bitstream.")
        self._observe(symbol)
        return symbol


class RangeEntropyCoder:
    """Exact adaptive arithmetic coder for quantized latents."""

    @staticmethod
    def compress(symbols: np.ndarray, q_min: int, q_max: int) -> bytes:
        """Encode integer symbols into a self-describing bitstream."""
        values = np.asarray(symbols).ravel().astype(np.int64)
        if values.size and (int(np.min(values)) < q_min or int(np.max(values)) > q_max):
            raise ValueError(f"symbols must lie in [{q_min}, {q_max}].")
        if q_max <= q_min:
            raise ValueError("q_max must be greater than q_min.")
        bit_width = max(1, int(np.ceil(np.log2(q_max - q_min + 1))))

        model = _AdaptiveModel(int(q_min), int(q_max))
        encoder = _ArithmeticEncoder()
        for value in values.tolist():
            model.encode(value, encoder)
        stream = encoder.finish()

        header = struct.pack(
            "<5sBBIiiII",
            _MAGIC,
            _VERSION,
            bit_width,
            values.size,
            int(q_min),
            int(q_max),
            len(stream),
            0,
        )
        return header + stream

    @staticmethod
    def decompress(payload: bytes) -> np.ndarray:
        """Decode a bitstream produced by :meth:`compress`."""
        header_size = struct.calcsize("<5sBBIiiII")
        if len(payload) < header_size:
            raise ValueError("Bitstream is shorter than its header.")
        magic, version, _bit_width, n_symbols, q_min, q_max, n_bytes, _reserved = struct.unpack(
            "<5sBBIiiII", payload[:header_size]
        )
        if magic != _MAGIC:
            raise ValueError("Bad magic: not a csicodec arithmetic bitstream.")
        if version != _VERSION:
            raise ValueError(f"Unsupported bitstream version {version}.")
        stream = payload[header_size : header_size + n_bytes]

        model = _AdaptiveModel(q_min, q_max)
        decoder = _ArithmeticDecoder(stream)
        symbols = np.empty(n_symbols, dtype=np.int32)
        for index in range(n_symbols):
            symbols[index] = model.decode(decoder)
        return symbols

    @staticmethod
    def bit_length(payload: bytes) -> int:
        """Exact serialized size in bits."""
        return len(payload) * 8
