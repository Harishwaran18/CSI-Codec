# API reference

## `csicodec.CSICodec`

```python
CSICodec.load(
    name: str,
    img_height: int = 32,
    img_width: int = 32,
    seed: int = 42,
    device: str = "cpu",
    checkpoint: str | Path | None = None,
) -> CSICodec
```

| Method | Description |
| :--- | :--- |
| `compress_bits(x)` | Returns `(bitstream, bits_per_report)` for `(B, 2, H, W)` CSI |
| `decompress_bits(bitstream, shape=None)` | Reconstructs `(B, 2, H, W)` CSI |
| `encode(x)` / `decode(z)` | Continuous latent access (neural presets) |
| `save(path)` / `load_state_dict(path)` | Checkpoint persistence (`weights_only=True`) |
| `describe()` | JSON-serialisable preset metadata |

Errors raise `csicodec.CodecError` for unknown presets, shape mismatches and malformed
bitstreams.

## `csicodec.data`

- `CSIDatasetBundle` — angular-delay samples plus a mandatory `ChannelDomain`.
- `build_deepmimo_suite(cfg, n_train, n_val, n_test)` — train/val/test, `mobility_30kmh`,
  `mobility_60kmh`, `mobility_120kmh` and `measured_like` splits.
- `load_cost2100(data_dir)` — COST2100 loader with an explicitly labelled offline fallback.
- `spatial_freq_to_angular_delay` / `angular_delay_to_spatial_freq` — orthonormal 2D
  DFT transforms.
- `standardize` / `destandardize` — zero-mean, unit-variance mapping into `[0, 1]`.
- `export_csi_splits_npz` — write a self-describing `.npz` archive.

## `csicodec.codebooks.TypeIICodebook`

```python
from csicodec.codebooks import TypeIICodebook, TypeIIConfig

codebook = TypeIICodebook(TypeIIConfig(n1=8, n2=4, o1=4, o2=4, num_beams_l=4, n_psk=8))
report = codebook.encode_channel(h_sf)          # (n_subcarriers, n_ports)
precoder = codebook.decode_precoder(report)     # unit-norm rows
print(report.bits_part1, report.bits_part2, report.bits_total)
```

`pack_report` / `unpack_report` produce and consume a bit-exact PMI payload.

## `csicodec.models`

- `UniformQATQuantizer(bit_width=4|8|16)` — straight-through uniform quantization.
- `RangeEntropyCoder.compress/decompress` — adaptive arithmetic coding with exact bit counts.
- `CsiNet`, `CRNet`, `MobilityRobustVAE` — the three codec families.
- `verify_csinet_gate(scenario, ratio, reproduced_cosine)` — Phase 4 gate checker.

## `csicodec.sim.downlink`

- `compute_tbs(...)` — TS 38.214 Clause 5.1.3.2 transport block size.
- `evaluate_downlink_link(h_true, h_hat, cfg=LinkConfig(...))` — MRT precoding, CQI
  selection, spectral efficiency and BLER-violation rate.
- `throughput_retained(h_true, h_hat)` — retained efficiency in percent.

## `csicodec.eval`

- `nmse_db`, `cosine_similarity`, `generalized_cosine_similarity`
- `evaluate_shift(codec, bundles)` — zero-shot mobility/shift evaluation
- `expected_calibration_error`, `reliability_curve`
- `pareto_frontier`, `plot_pareto_frontier`
