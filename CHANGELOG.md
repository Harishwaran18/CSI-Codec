# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this
project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.2.0] - 2026-12-10

### Added

- Rank-2 Type-II reporting per TS 38.214: `TypeIIConfig(rank=2)` (alias `n_layers`),
  per-layer beam selection (`i_1,1`/`i_1,2`), strongest coefficient, bitmap and Part-2
  payload, greedy successive-cancellation encoding against the residual, and a rank-aware
  decoder returning `(n_sc, n_layers, n_ports)`. Pack format v2; v1 archives still unpack.
- `transnet-8bit`: TransNet (Cui et al., 2022) patch-token transformer baseline, 1062
  bits/report, registered with the existing QAT quantizer.
- `contrib/sionna_csicodec_export.py`: Sionna RT exporter with `--scene`, `--from-npz` and
  `--synthetic` modes and a NumPy-only `cir_to_csi()`; Sionna stays an optional dependency.
- `schemas/benchmark.schema.json` (JSON Schema 2020-12) and CI validation of
  `artifacts/benchmark.json` against it.
- `publish-pypi` release job using PyPI Trusted Publishing (OIDC, no stored token) with
  PEP 740 attestations, plus `docs/releasing.md`.

### Changed

- `release.yml` runs on tag pushes and published releases; `github-release` creates the
  release when the tag has none and is limited to tag pushes.
- `BENCHMARK.md` regenerated with the seven-codec table on the full protocol.

### Tests

- 55 tests, including rank-2 bit accounting and layer orthogonality, the TransNet round
  trip, the benchmark schema contract and the Sionna archive round trip.

## [0.1.0] - 2026-12-09

### Fixed

- Link-level effective SINR now uses the squared generalized cosine per subcarrier, so
  near-empty delay taps no longer drag the mean SINR down and perfect CSI reproduces the
  configured SNR exactly.
- Malformed or truncated bitstreams raise `CodecError` instead of leaking JSON/decoder
  exceptions.
- `csicodec export` accepts `--n-delay`, and exported archives round-trip their scenario,
  carrier and velocity metadata.

### Added

- `csicodec` package with the `CSICodec.load()` preset API and self-describing bitstreams.
- Codec presets: `type2-nr`, `csinet-8bit`, `crnet-8bit`, `vae-4bit`, `vae-8bit`, `vae-16bit`.
- TS 38.214 Clause 5.2.2.2.3 Type-II codebook with 3-bit wideband amplitude, 1-bit subband
  amplitude, 4/8-PSK phase, `i_1,7` bitmap and bit-exact PMI packing/unpacking.
- Straight-through uniform quantization at 4/8/16 bits and an adaptive arithmetic coder
  (`RangeEntropyCoder`) with exact serialized bit counts.
- DeepMIMO-style angular-delay generator with shared multipath geometry, Doppler mobility
  splits (30/60/120 km/h) and an explicitly tagged `measured_like` split.
- COST2100 loader with a labelled offline fallback and the Phase 4 CsiNet reproduction gate.
- Downlink link-level simulator: MRT precoding, CQI selection, TS 38.214 Clause 5.1.3.2 TBS
  and throughput retained versus perfect CSI.
- Evaluation utilities: NMSE, cosine similarity, generalized cosine similarity, expected
  calibration error, reliability curves and the overhead–throughput Pareto frontier.
- CLI: `csicodec info | benchmark | verify-csinet | train | evaluate | export`.
- Strict provenance model: `ChannelDomain` plus `merge_with_explicit_labels`.
- Documentation set, CI (lint, types, tests, audit, wheel build), release workflow,
  issue forms, contribution guide and code of conduct.

[Unreleased]: https://github.com/Harishwaran18/CSI-Codec/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/Harishwaran18/CSI-Codec/releases/tag/v0.1.0
