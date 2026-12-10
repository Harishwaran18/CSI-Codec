# Roadmap

The roadmap is intentionally narrow: each item is tied to a reproducible acceptance gate.
Vote or comment on the linked issues if you want to influence priorities.

## v0.1.0 — reference implementation (shipped)

- [x] Apache-2.0 licensed `csicodec` package with a single `CSICodec.load()` API
- [x] Open TS 38.214 Type-II codebook with bit-exact PMI packing
- [x] 4/8/16-bit quantization-aware training with straight-through estimators
- [x] Exact adaptive arithmetic entropy coding for quantized latents
- [x] Downlink link-level simulator (CQI selection + Clause 5.1.3.2 TBS)
- [x] Mobility splits at 30/60/120 km/h and measured-like shift evaluation
- [x] Strict dataset provenance enforcement
- [x] Reproducible benchmark, Pareto frontier figure and CI

## v0.2.0 — multi-rank and ecosystem hooks (shipped 2026-12-10)

- [x] Rank-2 Type-II reporting with orthogonal layer separation
- [x] TransNet transformer baseline (`transnet-8bit`)
- [x] JSON Schema contract for `artifacts/benchmark.json`, validated in CI
- [x] Sionna RT export recipe (`contrib/sionna_csicodec_export.py`)
- [x] PyPI trusted publishing with PEP 740 attestations

## v0.3.0 — implicit feedback and finer reporting

- [ ] Rank-3/4 Type-II reporting (extends the rank-2 pack format v2)
- [ ] Implicit feedback: predict RI/PMI/CQI from the latent without full CSI reconstruction
- [ ] Configurable subband granularity matching RRC `csi-ReportConfig`
- [ ] CSI-ReportConfig-aware overhead accounting

## v0.4.0 — cross-carrier and domain adaptation

- [ ] Band-agnostic positional encodings for FR1 ↔ FR2 transfer
- [ ] Few-shot fine-tuning protocol for measured-like domains
- [ ] Calibration-aware CQI prediction (ECE-targeted training)

## v0.5.0 — ecosystem integration

- [ ] DeepMIMO and Sionna import/export round-trip tests
- [ ] ONNX / TorchScript export of the encoder and decoder
- [ ] Published COST2100 reproduction report with converged training

## How to help

- Pick an unchecked item and open a design issue first.
- Benchmark runs on new hardware are valuable — see the benchmark submission template.
- Documentation, examples and figures are always appreciated.
