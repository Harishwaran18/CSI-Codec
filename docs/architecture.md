# Architecture

This page describes how a CSI report travels through `csi-codec`, from a channel tensor to a
bitstream, back to a precoder, and finally to a spectral-efficiency number.

## Design goals

| Goal | Consequence in the code |
| :--- | :--- |
| Numbers must be reproducible | Every generator, split and training run takes `seed`; no hidden globals |
| Overhead must be real | Latents are arithmetic-coded; `bits_per_report` is the serialized payload size |
| Baselines must be comparable | The 3GPP Type-II codebook shares the same data, splits and link simulator |
| Data must be attributable | `ChannelDomain` is mandatory on every bundle; mixing needs explicit labels |
| Runs on a laptop | CPU tests in ~4 s; the reference benchmark completes in minutes |

## End-to-end flow

```mermaid
flowchart TD
    subgraph data[Data layer]
        A[DeepMIMO / COST2100 / measured-like channels] --> B[2D DFT to angular-delay]
        B --> C[Standardise, clip at 3σ, map to 0..1]
        C --> D[Train / val / test + mobility + measured_like]
    end
    subgraph codec[Codec layer]
        D --> E{Type-II or neural?}
        E -->|Type-II| F[Beam selection, amplitude/phase quantisation, PMI packing]
        E -->|Neural| G[Encoder → latent → 4/8/16-bit QAT]
        G --> H[Adaptive arithmetic coder]
    end
    subgraph link[Link layer]
        F --> I[Precoder]
        H --> J[Decoded CSI Ĥ]
        I --> K[MRT precoding]
        J --> K
        K --> L[Effective SINR → CQI]
        L --> M[TS 38.214 §5.1.3.2 TBS]
        M --> N[Spectral efficiency, retained %]
    end
```

## Data layer (`csicodec.data`)

### Provenance

`CSIDatasetBundle` requires a `ChannelDomain`:

| Domain | Meaning |
| :--- | :--- |
| `ray_traced` | Deterministic ray-traced or geometric multipath generation (DeepMIMO-style) |
| `simulated_cost2100` | COST2100 statistical model, real data or labelled fallback |
| `measured_like` | Perturbed geometry / noise stand-in for measured captures |

`validate_homogeneous_domain()` raises `ProvenanceError` when bundles with different domains
are combined. `merge_with_explicit_labels()` is the only sanctioned way to mix them, and it
keeps a per-sample domain vector.

### Angular-delay representation

```python
from csicodec.data.preprocessing import spatial_freq_to_angular_delay

h_ad = spatial_freq_to_angular_delay(h_sf, n_delay=32)   # (B, N_delay, N_tx) complex
```

Both transforms use `norm="ortho"`, so the transform is unitary and energy is preserved.
Truncating to the first `N_delay` taps keeps the dominant delay spread; the rest is discarded
exactly as in CsiNet-style preprocessing.

### Channel model

`generate_channels()` builds dual-polarised UPA channels:

1. A drop point draws `n_paths` azimuth/elevation angles, delay taps, phases and powers.
2. Snapshots inside a drop share that geometry but differ by Doppler phase
   (`f_d = v f_c / c`), small angular drift and thermal noise.
3. Ports are ordered `[pol 0 spatial..., pol 1 spatial...]` with spatial index `i1*N2 + i2`,
   matching 3GPP antenna-port numbering, so the Type-II codebook applies without reindexing.

This matters: if every sample draws an independent geometry, the compression task becomes
unlearnable and every codec collapses to predicting the mean.

### Splits

| Split | Construction |
| :--- | :--- |
| `train` / `val` / `test` | Disjoint random subsets of one channel pool (COST2100-style) |
| `mobility_30kmh` / `_60kmh` / `_120kmh` | Same geometry, different Doppler |
| `measured_like` | New geometry, +4 paths, 9° angular jitter, noise, `measured_like` tag |

### Normalisation

`standardize()` returns zero-mean/unit-variance statistics; values are clipped at ±3σ and
affinely mapped to `[0, 1]`. `standardize_with()` applies statistics fitted on the training
split to any other split, so shift studies never leak test statistics. `destandardize()` is
the inverse used before every fidelity metric — otherwise the `[0, 1]` DC offset dominates
NMSE and cosine similarity.

## Codec layer

| Preset | Class | Latent | Notes |
| :--- | :--- | :--- | :--- |
| `type2-nr` | `TypeIICodebook` | PMI fields | Analytic, no training |
| `csinet-8bit` | `CsiNet` | 128 floats | 3 stride-2 convs + RefineNet decoder |
| `crnet-8bit` | `CRNet` | 128 floats | `1x9/9x1` and `1x5/5x1` multi-resolution blocks |
| `transnet-8bit` | `TransNet` | 128 floats | `4x4` patch tokens, 2 pre-norm MHSA blocks each way |
| `vae-4bit`/`8bit`/`16bit` | `MobilityRobustVAE` | 256 floats | Spectral-normalised encoder, Gaussian latent |

### Quantization-aware training

`UniformQATQuantizer` uses a symmetric uniform grid with `levels = 2**(b-1) - 1` and a
straight-through estimator:

```python
q = round(clip(z / step, -levels, levels))          # forward
z_q = z + (q * step - z).detach()                   # backward: identity gradient
```

Because the decoder sees quantized inputs during training, it does not collapse when the same
weights are used at inference with real quantization.

### Entropy coding

`RangeEntropyCoder` is a 32-bit arithmetic coder with a PPM-style escape and adaptive
frequency tables per context. Each symbol is a quantized latent integer in `[-levels, levels]`.
`compress()` returns bytes; `len(payload) * 8` is the reported payload size. No entropy
estimator is involved anywhere in the measurement path.

## Container format

```
+--------+-----------+------------------+------------------+
| magic  | json_len  | JSON header      | arithmetic-coded |
| 4 B    | 4 B       | json_len bytes   | payload          |
+--------+-----------+------------------+------------------+
```

The JSON header holds `preset`, `kind`, `bit_width`, `latent_shape`, `input_shape` and `seed`.
It is excluded from `bits_per_report` on purpose: in a real system this metadata is configured
by RRC (`CSI-ReportConfig`) rather than fed back per report.

## Link layer (`csicodec.sim.downlink`)

1. **Precoding** — MRT with the reconstructed channel (`w = ĥ / ||ĥ||`).
2. **Effective SINR** — evaluated against the *true* channel, so reconstruction error shows up
   as interference.
3. **CQI selection** — the largest CQI whose required SINR is met, using TS 38.214
   Table 5.2.2.1-2 (64-QAM) or 5.2.2.1-3 (256-QAM).
4. **TBS** — TS 38.214 Clause 5.1.3.2, including the `N_info <= 3824` lookup and the
   closed-form case above it.
5. **Metrics** — spectral efficiency (bps/Hz), BLER-violation rate and
   `throughput_retained_percent` against perfect CSI.

## Evaluation (`csicodec.eval`)

- `nmse_db`, `cosine_similarity`, `generalized_cosine_similarity`
- `evaluate_shift` — per-split fidelity and retained throughput, with normalisation fitted on
  the reference split
- `expected_calibration_error`, `reliability_curve`
- `pareto_frontier`, `plot_pareto_frontier`

## Extending the package

1. Implement `encode`/`decode` on an `nn.Module` with a fixed `latent_shape`.
2. Register a `CodecSpec` in `PRESETS` (`src/csicodec/api.py`).
3. Add the preset to the round-trip test in `tests/test_models_api.py`.
4. Regenerate `BENCHMARK.md` and document the codec here.

## Determinism guarantees

- `numpy.random.default_rng(seed)` everywhere; no legacy global RNG.
- `torch.manual_seed(seed)` before model construction and before each training run.
- Split permutations are drawn from a dedicated generator seeded by the run seed.
- The same commit + command + seed reproduces the same `benchmark.json` on the same CPU
  backend (floating-point reductions may differ across BLAS builds).

## ONNX inference

Install the optional extra with `pip install 'csicodec[onnx]'`, then export a neural preset:

```bash
csicodec export-onnx --preset vae-8bit --out artifacts/onnx
```

By default the graphs use the reference initialisation; pass `--checkpoint` to export
compatible trained weights. Batch size `B` is dynamic. The spatial shape is fixed at the
preset default of 32 × 32, using float32 tensors.

| File | Input | Output |
| --- | --- | --- |
| `encoder.onnx` | `csi`: `(B, 2, 32, 32)` in `[0, 1]` | `latent`: `(B, 16, 4, 4)` for VAE, `(B, 128)` otherwise |
| `decoder.onnx` | `latent`: same shape as the encoder output | `csi`: `(B, 2, 32, 32)` in `[0, 1]` |

These graphs implement continuous `encode()` and `decode()`, not the quantization and
arithmetic coding used by `compress_bits()` and `decompress_bits()`. The Type-II
codebook is not a neural preset and cannot be exported.
