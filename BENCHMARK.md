# BENCHMARK.md — Overhead, Cosine Similarity, and End-to-End Throughput

> **Regeneration rule:** every number below is produced by
> `csicodec benchmark --write-markdown` on the checked-out commit.
> Nothing here is hand-edited.

## Provenance

- Channel source: deterministic DeepMIMO-style angular-delay generator (`ray_traced`), `n_tx=32`, `n_subcarriers=64`, `n_delay=32`.
- Split: `test` (32 samples), normalisation fitted on `train` only.
- Seed `42`, SNR `10.0` dB, MRT precoding, TS 38.214 TBS.
- Neural presets trained for `150` QAT epochs on the `train` split of this run; `type2-nr` is the analytic 3GPP codebook (no training).
- Metrics are computed on the raw angular-delay scale (after undoing the standardisation) so that the DC offset does not inflate NMSE or cosine similarity.
- `type2-nr` reconstructs a rank-1 precoder, not the channel itself: its NMSE/cosine are reported for completeness but only its throughput row is comparable.

## Overhead vs. fidelity vs. throughput

| Codec | Bits / report | NMSE (dB) | Cosine | Spectral eff. (bps/Hz) | Throughput retained |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Perfect CSI | — | 0.00 | 1.000 | 2.73 | 100.0% |
| type2-nr | 216 | 11.22 | 0.036 | 1.70 | 62.1% |
| csinet-8bit | 1040 | 0.31 | 0.169 | 0.60 | 22.0% |
| crnet-8bit | 1028 | 0.42 | 0.263 | 0.60 | 22.0% |
| transnet-8bit | 1062 | 0.89 | 0.194 | 0.38 | 13.8% |
| vae-4bit | 976 | -4.48 | 0.805 | 0.88 | 32.1% |
| vae-8bit | 2079 | -4.51 | 0.807 | 0.88 | 32.1% |
| vae-16bit | 4285 | -4.56 | 0.809 | 0.88 | 32.1% |

## Mobility breakdown

Zero-shot evaluation on Doppler-shifted splits; normalisation is fitted on the
static `test` split. Cells show `retained throughput (NMSE dB)`.

| Codec | static test | 30 km/h | 60 km/h | 120 km/h | measured-like |
| :--- | :---: | :---: | :---: | :---: | :---: |
| csinet-8bit | 22.0% (0.31) | 22.0% (0.59) | 13.8% (0.57) | 13.8% (0.60) | 13.8% (0.52) |
| vae-8bit | 32.1% (-4.51) | 32.1% (-3.42) | 32.1% (-3.54) | 32.1% (-3.46) | 32.1% (-3.08) |

## Phase 4 CsiNet gate

The gate compares a *trained* CsiNet against Wen et al. (2018). Run:

```bash
csicodec train --preset csinet-8bit --epochs 50
csicodec verify-csinet --scenario indoor --ratio 1/16 \
    --checkpoint checkpoints/csinet-8bit.pt
```
