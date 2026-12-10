# PROGRESS.md — `csi-codec` engineering & decision log

## Session log — 2025-12-09

### Decisions

1. **3GPP references** — physical-layer two-sided AI/ML CSI compression is documented against
   **TR 38.843** (GCS/NMSE metrics, mobility and scenario generalization) alongside
   **TR 37.817** (AI/ML data collection framing) and **TS 38.214** (Clauses 5.2.2.2.3,
   5.2.2.1, 5.1.3.2).
2. **Exact entropy coding** — `RangeEntropyCoder` implements a Witten–Neal–Cleary 32-bit
   arithmetic coder with a PPM-style escape, so `compress_bits` reports a real serialized
   payload size rather than an entropy estimate.
3. **Provenance is mandatory** — `ChannelDomain` (`ray_traced`, `simulated_cost2100`,
   `measured_like`) is required on every `CSIDatasetBundle`; unlabeled mixing raises
   `ProvenanceError`, and `merge_with_explicit_labels` keeps per-sample tags.
4. **Split strategy** — train/val/test are disjoint random subsets of one channel pool (as in
   COST2100/DeepMIMO workflows). Mobility splits reuse the same geometry with a different
   Doppler shift; the `measured_like` split draws a new geometry with extra paths and noise.
5. **Standardisation instead of min-max** — sparse, heavy-tailed angular-delay CSI is
   standardised (zero mean, unit variance, clipped at 3σ) before the affine map to `[0, 1]`.
   Plain min-max scaling was dominated by a single outlier and made every codec look good on
   a constant image.
6. **Metrics on the raw scale** — NMSE and cosine similarity are computed after undoing
   standardisation, otherwise the `[0, 1]` DC offset dominates both metrics.
7. **No fabricated benchmarks** — `BENCHMARK.md` is produced by `csicodec benchmark
   --write-markdown`. Neural rows are explicitly labelled as a short-budget reference run.

### Implemented

| Area | Files |
| :--- | :--- |
| Public API + container format | `src/csicodec/api.py`, `src/csicodec/__init__.py` |
| Data + provenance | `data/provenance.py`, `data/preprocessing.py`, `data/deepmimo.py`, `data/cost2100.py`, `data/export.py` |
| Models | `models/csinet.py`, `models/crnet.py`, `models/vae.py`, `models/quantization.py` |
| Codebook | `codebooks/type2_nr.py` |
| Link simulation | `sim/downlink.py` |
| Evaluation | `eval/metrics.py`, `eval/shift.py`, `eval/pareto.py` |
| Training + CLI | `train.py`, `cli.py` |
| Tests | `tests/` — 45 tests, CPU-only |
| Docs + community | `README.md`, `docs/*`, `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `SECURITY.md`, `GOVERNANCE.md`, `SUPPORT.md`, `ROADMAP.md`, `CHANGELOG.md`, `CITATION.cff` |
| CI/CD | `.github/workflows/{ci,release,pages}.yml`, issue forms, dependabot |

### Post-review fixes

- **Link metric** — `evaluate_downlink_link` originally divided the squared inner product by
  the true power only, with a `1e-12` floor on the denominator. Angular-delay tensors are
  sparse, so empty delay taps (power ~1e-14) hit the floor and were scored as ~0.04 gain,
  which dragged perfect-CSI SINR from 10 dB down to 2-6 dB. The metric is now the squared
  generalized cosine per subcarrier (scale-free), and a regression test pins
  `perfect CSI → SINR == snr_db` with near-zero taps.
- **Bitstream robustness** — corrupt headers and truncated payloads now raise `CodecError`.
- **Export round-trip** — `load_deepmimo_export` restores scenario/carrier/velocity metadata;
  the CLI export subcommand accepts `--n-delay`.

### Verified locally

- `pytest -q` → 45 passed
- `ruff check src tests examples contrib` → clean
- `ruff format --check` → clean
- `mypy src/csicodec` → success, 23 source files
- `csicodec benchmark --write-markdown` → regenerated `BENCHMARK.md`, `artifacts/benchmark.json`,
  `artifacts/pareto_frontier.png`

### Compute log

- CPU-only runs (no GPU). The committed benchmark used 1024 training samples and 150 QAT
  epochs per neural preset; see the regeneration command in `BENCHMARK.md`.
- GPU-hours: `0.00` (all numbers are CPU-generated and reproducible).

### Publication

- `main` pushed and green: CI on Python 3.10/3.11/3.12 (ruff, mypy, 45 tests), dependency
  audit of the runtime closure, wheel + sdist build, benchmark smoke test.
- `Docs` workflow renders `docs/*.md` to the `gh-pages` branch on every push.
- `v0.1.0` released with the wheel and sdist attached.
- Five contributor-ready issues opened (rank-2 Type-II, TransNet baseline, PyPI publishing,
  Sionna export recipe, benchmark JSON Schema).
- Repository description, topics, homepage and Pages serving still need one manual pass in
  the GitHub UI: the automation token has no `administration` scope (HTTP 403). Checklist:
  `docs/github-profile.md`.

### Known limitations

- Rank-1 Type-II reporting only; subband granularity is fixed per run.
- Neural codecs are trained briefly for the reference benchmark; published CsiNet accuracy
  requires the full COST2100 protocol (`csicodec train --epochs 300`).
- DeepMIMO/COST2100 data are optional: the offline generators are clearly labelled.

## Session log — 2026-12-10 (v0.2.0)

### Shipped

- **Rank-2 Type-II reporting** (`#13`) — per-layer beams, bitmap, strongest coefficient and
  Part-2 payload; greedy successive-cancellation encoding against the residual keeps the two
  layers orthogonal; pack format v2 with v1 backward compatibility. `TypeIIConfig(rank=2)`
  (alias `n_layers`) reports 400 bits versus 232 at rank 1 on the 32-port UPA.
- **TransNet baseline** (`#16`) — `transnet-8bit` at 1062 bits/report, 0.89 dB NMSE,
  13.8% retained throughput; registered with the existing QAT quantizer.
- **Benchmark JSON Schema** (`#12`, contributor PR `#11` by @TheNinoDev) — draft 2020-12
  contract validated in CI, so `artifacts/benchmark.json` cannot drift.
- **Sionna RT export recipe** (`#14`) — `contrib/sionna_csicodec_export.py` with `--scene`,
  `--from-npz` and `--synthetic`; Sionna stays optional and the archive is tagged
  `domain="ray_traced"`.
- **PyPI Trusted Publishing** (`#15`) — OIDC `publish-pypi` job with PEP 740 attestations,
  armed by the `PYPI_PUBLISH` repository variable; `docs/releasing.md` documents the setup.

### Notes

- `BENCHMARK.md` regenerated on the full protocol; pre-existing rows reproduced to rounding,
  which is the reproducibility check for the new row.
- Test suite: 48 → 55 tests. `ruff`, `ruff format`, `mypy` clean on the merged tree.
- Repository settings (description, topics, Pages) still need the manual pass in
  `docs/github-profile.md`: the automation token has no `administration` scope.
