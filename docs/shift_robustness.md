# Mobility and distribution shift

Aligned with **3GPP TR 38.843** (AI/ML for the NR air interface), which names mobility
mismatch, scenario shift and configuration shift as the dominant generalization risks for
two-sided CSI compression.

## What is evaluated

| Split | How it is built | What it tests |
| :--- | :--- | :--- |
| `test` | Disjoint subset of the training channel pool | Static baseline |
| `mobility_30kmh` | Same geometry, Doppler shift for 30 km/h | Speed mismatch |
| `mobility_60kmh` | Same geometry, 60 km/h | Speed mismatch |
| `mobility_120kmh` | Same geometry, 120 km/h | Speed mismatch |
| `measured_like` | New geometry, +4 paths, 9° angular jitter, noise | Scenario + hardware shift |

Doppler is `f_d = v f_c / c`, applied as `exp(j 2π f_d cos(θ) t)` per path. Normalisation
statistics always come from the reference split, so no target information leaks into the
evaluation.

## Running it

```bash
csicodec evaluate --preset vae-8bit --checkpoint checkpoints/vae-8bit.pt \
    --n-test 32 --snr-db 10 --out artifacts/shift.json
```

`artifacts/shift.json` contains, per split:

| Key | Meaning |
| :--- | :--- |
| `nmse_db`, `cosine` | Fidelity on the raw angular-delay scale |
| `bits_per_sample` | Real payload bits per report |
| `spectral_efficiency_bps_hz` | Link-level efficiency with reconstructed CSI |
| `perfect_spectral_efficiency_bps_hz` | Upper bound with perfect CSI |
| `throughput_retained_percent` | Ratio of the two |
| `predicted_cqi`, `realized_sinr_db` | Link adaptation decision and realized SINR |
| `bler_violation_rate` | Fraction of subcarriers below the CQI threshold |
| `confidence`, `success` | Inputs for the calibration analysis |

`mobility_degradation()` converts these into percentage loss relative to the static split.

## Reading the numbers

- **Fidelity and throughput can disagree.** A codec can keep cosine similarity while losing
  CQI levels, because link adaptation is a staircase: small SINR losses can drop a whole CQI
  step.
- **Doppler matters through the encoder's receptive field, not through the input scale.** The
  input statistics barely change with speed; what changes is the phase progression across
  snapshots.
- **`measured_like` is the hardest split** by construction: new geometry, more paths, angular
  jitter and noise. A large gap there is expected and is the number to watch when claiming
  generalization.

## Calibration

`expected_calibration_error()` and `reliability_curve()` compare the codec's confidence (CQI
normalised by 15) with the realised success of that CQI choice. A well-calibrated codec keeps
ECE low across splits; over-confident predictions show up as observed accuracy below the
diagonal.

```python
from csicodec.eval.shift import expected_calibration_error, reliability_curve

ece = expected_calibration_error(confidences, successes)
curve = reliability_curve(confidences, successes)
```

## Reproducing the shift table

The benchmark runs `evaluate_shift` for `csinet-8bit` and `vae-8bit` and writes the mobility
table into [`BENCHMARK.md`](../BENCHMARK.md). Regenerate with:

```bash
csicodec benchmark --write-markdown
```
