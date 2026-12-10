# csi-codec documentation

Reproducible neural CSI-feedback compression for 5G NR massive MIMO, with an open
3GPP TS 38.214 Type-II codebook reference and an end-to-end downlink link-level simulator.

[![CI](https://github.com/Harishwaran18/CSI-Codec/actions/workflows/ci.yml/badge.svg)](https://github.com/Harishwaran18/CSI-Codec/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](../LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue)](../pyproject.toml)

## Start here

| Document | What it covers |
| :--- | :--- |
| [Quickstart](quickstart.md) | Install, first bitstream, CLI walkthrough |
| [Architecture](architecture.md) | End-to-end pipeline, models, entropy coding |
| [API reference](api.md) | `CSICodec`, presets, metrics, codebook |
| [Benchmarking](benchmarking.md) | How `BENCHMARK.md` is produced and how to reproduce it |
| [Type-II codebook](type2_codebook.md) | TS 38.214 Clause 5.2.2.2.3 mapping |
| [Shift robustness](shift_robustness.md) | Mobility, scatterer and measured-like shift |
| [Release report template](release_report_template.md) | Validation report skeleton used for every release |
| [Releasing](releasing.md) | Version bump, tag, PyPI trusted publishing and verification |
| [Publishing checklist](github-profile.md) | Repo settings, profile README and growth checklist |

## What the package gives you

- **One API, many codecs** — `CSICodec.load("vae-8bit")` and friends, with exact
  arithmetic-coded bitstreams instead of entropy estimates.
- **Standards anchor** — a readable TS 38.214 Type-II codebook with bit-exact PMI packing.
- **Throughput, not just NMSE** — reconstructed CSI is fed through CQI selection and
  Clause 5.1.3.2 TBS computation to report retained spectral efficiency.
- **Provenance enforcement** — ray-traced, COST2100-simulated and measured-like channels can
  never be mixed silently.
- **Offline-first** — deterministic seeds, no paid APIs, CPU-friendly tests.

## Contributing

See [CONTRIBUTING.md](../CONTRIBUTING.md) and the
[open issues](https://github.com/Harishwaran18/CSI-Codec/issues?q=is%3Aissue+is%3Aopen).
Good first issues are labelled `good first issue`.
