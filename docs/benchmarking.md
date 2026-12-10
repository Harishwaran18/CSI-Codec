# Benchmarking

`BENCHMARK.md` is a generated artifact, not a hand-edited table.

## Reproduce

```bash
csicodec benchmark --n-train 512 --n-val 64 --n-test 32 --train-epochs 20 \
  --seed 42 --write-markdown
```

Outputs:

| Artifact | Contents |
| :--- | :--- |
| `artifacts/benchmark.json` | Full results, config, provenance, mobility breakdown |
| `artifacts/pareto_frontier.png` | Overhead vs throughput-retained frontier |
| `BENCHMARK.md` | Human-readable tables regenerated from the run |

## Machine-readable contract

`artifacts/benchmark.json` is described by
[`schemas/benchmark.schema.json`](../schemas/benchmark.schema.json) (JSON Schema draft
2020-12). The schema covers `config`, `provenance`, every `results[]` row and the
`mobility{}` breakdown. The `benchmark-smoke` CI job validates the freshly generated file
against it, and the same check runs locally in
`tests/test_cli.py::test_benchmark_writes_artifacts`:

```bash
pytest -q tests/test_cli.py::test_benchmark_writes_artifacts
```

## What is measured

1. **Feedback overhead** — payload bits per CSI report. Neural presets report the real
   arithmetic-coded payload length; `type2-nr` additionally reports the analytic TS 38.214
   PMI size (`report.bits_total`).
2. **Fidelity** — NMSE (dB) and cosine similarity on the raw angular-delay scale, so the
   min-max/standardisation DC offset cannot inflate the score.
3. **Link-level throughput** — reconstructed CSI drives MRT precoding; the realized SINR
   selects a CQI from TS 38.214 Table 5.2.2.1-2, and Clause 5.1.3.2 gives the TBS. The
   retained spectral efficiency is the ratio against perfect CSI.
4. **Mobility** — the same codec is evaluated on 30/60/120 km/h splits with normalisation
   statistics fitted on the static test split.

## Rules

- Never hand-edit `BENCHMARK.md`; CI regenerates it on demand.
- Any change that alters a number must include the regenerated file and the exact command.
- Report the commit SHA, hardware and command when submitting a benchmark issue.
- Synthetic fallbacks must stay labelled: `bundle.metadata["synthetic"] is True`.

## Interpreting short runs

The default run is CPU-friendly (512 training samples, 20 QAT epochs). It verifies the full
pipeline end to end and is *not* a claim about converged accuracy. For published-quality
numbers, train for hundreds of epochs on the full dataset:

```bash
csicodec train --preset csinet-8bit --epochs 300 --n-train 4096
csicodec verify-csinet --scenario indoor --ratio 1/16 --checkpoint checkpoints/csinet-8bit.pt
```
