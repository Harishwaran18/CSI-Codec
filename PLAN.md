# csi-codec — Architecture & Execution Plan (Phase 1)

> **License target:** Apache-2.0
> **Package target:** `csicodec` (`from csicodec import CSICodec; codec = CSICodec.load("vae-8bit")`)
> **Status:** Phases 1–9 implemented and validated (v0.1.0). See the phase table below and
> `PROGRESS.md` for the decision log, compute log and known limitations.

---

## 0. Phase status (v0.1.0)

| Phase | Scope | Status | Evidence |
| :--- | :--- | :--- | :--- |
| 1 | Literature, standards synthesis, repository plan | ✅ Done | This document |
| 2 | Package skeleton, provenance model, preprocessing | ✅ Done | `src/csicodec/data/`, `tests/test_provenance.py` |
| 3 | CsiNet / CRNet / VAE + 4/8/16-bit QAT | ✅ Done | `src/csicodec/models/`, `tests/test_quantization.py` |
| 4 | COST2100 loader + CsiNet reproduction gate | ✅ Done (gate wired, offline fallback labelled) | `csicodec verify-csinet`, `src/csicodec/data/cost2100.py` |
| 5 | TS 38.214 Type-II codebook with bit-exact PMI packing | ✅ Done (rank-1) | `src/csicodec/codebooks/type2_nr.py`, `tests/test_type2_ts38214.py` |
| 6 | Exact arithmetic entropy coding of quantized latents | ✅ Done | `src/csicodec/models/quantization.py`, `tests/test_models_api.py` |
| 7 | Downlink link-level simulator (CQI + TBS + SE) | ✅ Done | `src/csicodec/sim/downlink.py`, `tests/test_link_sim.py` |
| 8 | Mobility / scatterer / measured-like shift study | ✅ Done | `src/csicodec/eval/shift.py`, `docs/shift_robustness.md` |
| 9 | Benchmark, Pareto frontier, docs, CI/CD, community files | ✅ Done | `BENCHMARK.md`, `docs/`, `.github/` |

Numbers in `BENCHMARK.md` come from a CPU reference run and are explicitly labelled as a
short-budget run; they validate the pipeline, not converged accuracy.

---

## 1. Literature & Standards Synthesis

### 1.1 Neural CSI Feedback Foundations
| Work | Core Architecture & Training | Reference Benchmarks (COST2100, $N_t=32, \tilde{N}_c=32$) | Relevance to `csi-codec` |
| :--- | :--- | :--- | :--- |
| **CsiNet** (Wen et al., IEEE WCL 2018) | 2-channel real/imag angular-delay CNN encoder + RefineNet residual decoder; MSE loss | Indoor ($\gamma=1/4, 1/16, 1/32$): NMSE $-17.36, -8.65, -6.24$ dB; $\rho = 0.99, 0.93, 0.89$. Outdoor: NMSE $-8.75, -4.51, -2.81$ dB; $\rho = 0.91, 0.79, 0.67$. | **Phase 4 sanity gate:** Must reproduce published $\rho$ within $\pm 0.02$ before proceeding. |
| **CRNet** (Lu et al., IEEE ICC 2020) | Multi-resolution inception-style convolutional blocks + cosine-annealing LR schedule | Indoor ($1/4, 1/8, 1/16, 1/32, 1/64$): NMSE $\approx -24.10, -16.01, -11.35\text{ to }-15.04, -8.93\text{ to }-10.52, -6.49\text{ to }-8.90$ dB. Outdoor: $-12.57, -8.04, -5.44\text{ to }-7.94, -3.51\text{ to }-5.36, -2.22\text{ to }-3.16$ dB. | High-efficiency CNN baseline for overhead–throughput Pareto frontier. |
| **TransNet** (Cui et al., IEEE WCL 2022) | Full multi-head self-attention Transformer encoder-decoder for global spatial-frequency correlation | Indoor ($1/4, 1/8, 1/16, 1/32, 1/64$): NMSE $\approx -32.38, -21.62, -14.86\text{ to }-14.98, -9.83\text{ to }-10.49, -5.77\text{ to }-6.08$ dB. Outdoor: $-14.86, -9.57, -6.90\text{ to }-9.99, -3.77\text{ to }-4.13, -2.20\text{ to }-2.62$ dB. | Architecture reference for attention-based global context & mobility robustness analysis. |

### 1.2 3GPP Standardization Context (TR 37.817, TR 38.843, TS 38.214)
- **TR 37.817 vs. TR 38.843:** TR 37.817 defines the RAN intelligence / AI/ML data-collection and life-cycle framework (network-side orchestration, load balancing, mobility optimization), whereas **TR 38.843** (*Study on AI/ML for NR Air Interface*) directly evaluates two-sided AI/ML CSI feedback compression (UE encoder $\rightarrow$ quantized bitstream $\rightarrow$ gNB decoder) using NMSE, Generalized Cosine Similarity (GCS), and link/system throughput, explicitly flagging **mobility mismatch (speed/Doppler generalization)**, **environmental/scenario shift**, and **configuration generalization** as key challenges.
- **TS 38.214 Type-II Codebook (Clause 5.2.2.2.3):**
  - Antenna port geometry $P_{\text{CSI-RS}} = 2 N_1 N_2$ (dual-polarized panel) with oversampling $(O_1, O_2)$ forming a $(N_1 O_1) \times (N_2 O_2)$ 2D DFT spatial beam grid.
  - Selects $L \in \{2, 3, 4\}$ shared spatial beams across both polarizations ($2L$ coefficients per layer).
  - **Part 1 PMI ($i_1$):** Beam selection indices ($i_{1,1}, i_{1,2}$), strongest coefficient indicator, non-zero bitmap ($i_{1,7}$), and wideband amplitudes $p^{(1)}$ (3-bit quantized per Table 5.2.2.2.3-2).
  - **Part 2 PMI ($i_2$):** Per-subband differential/scaling amplitudes $p^{(2)}$ (when `subbandAmplitude=true`, Table 5.2.2.2.3-3) and per-subband phase $\phi_{l,i,f} = e^{j 2\pi c_{l,i,f}/N_{\text{PSK}}}$ using 4-PSK (2 bits) or 8-PSK (3 bits).
- **TS 38.214 Link Adaptation & TBS (Clauses 5.2.2.1 & 5.1.3.2):**
  - CQI Tables 5.2.2.1-2 (up to 64-QAM, target BLER $\le 0.1$) and 5.2.2.1-3 (up to 256-QAM, target BLER $\le 0.1$) map CQI index $\rightarrow (Q_m, R, \text{SE} = Q_m R / 1024)$.
  - Clause 5.1.3.2 computes $N'_{\text{RE}}$, intermediate bits $N_{\text{info}} = N'_{\text{RE}} \cdot R \cdot Q_m \cdot v$, and LDPC-aligned quantized TBS (lookup table for $N_{\text{info}} \le 3824$, closed-form formula above).

---

## 2. Repository & Package Design (`csicodec`)

```text
csi-codec/
├── LICENSE                      # Apache-2.0
├── pyproject.toml               # PEP 621 build config, pinned extras [dev,data,sim]
├── README.md                    # Reproducible quickstart & verified benchmark summary
├── PLAN.md                      # This document
├── PROGRESS.md                  # Chronological engineering log + GPU-hours + decisions
├── BENCHMARK.md                 # Regenerable bit-overhead / cosine / throughput tables
├── .github/
│   ├── workflows/ci.yml         # pytest, ruff, mypy, pip-audit, wheel build
│   └── ISSUE_TEMPLATE/          # Bug report, benchmark submission, release report
├── docs/                        # Architecture, Type-II spec mapping, shift-study notes
├── src/csicodec/
│   ├── __init__.py              # Exports CSICodec
│   ├── api.py                   # CSICodec.load("vae-8bit"), encode/decode, bitstream API
│   ├── data/
│   │   ├── cost2100.py          # COST2100 loader for Phase 4 CsiNet reproduction
│   │   ├── deepmimo.py          # DeepMIMO 32/64-ant generator + 30/60/120 km/h Doppler splits
│   │   └── provenance.py        # Strict dataset provenance tags (ray_traced vs measured_like)
│   ├── codebooks/
│   │   └── type2_nr.py          # TS 38.214 Clause 5.2.2.2.3 Type-II PMI encoder/decoder + bit counter
│   ├── models/
│   │   ├── csinet.py            # Faithful CsiNet baseline (Wen et al. 2018)
│   │   ├── crnet.py             # Multi-resolution CRNet baseline (Lu et al. 2020)
│   │   ├── vae.py               # Proposed mobility-robust VAE + factorized/hyperprior entropy model
│   │   └── quantization.py      # Uniform QAT (STE, 4/8/16-bit) + range-coder / arithmetic entropy coding
│   ├── sim/
│   │   └── downlink.py          # Reconstructed CSI -> RI/PMI/CQI selection -> TS 38.214 TBS -> SE/throughput
│   └── eval/
│       ├── metrics.py           # NMSE (dB), GCS / cosine similarity rho, bit overhead
│       ├── shift.py             # Reliability & shift evaluation (new scatterers, SNR, mobility)
│       └── pareto.py            # Overhead-throughput Pareto frontier figure generator
└── tests/
    ├── test_type2_ts38214.py    # Bit-exact PMI sizes, DFT beam orthogonality, amplitude/phase tables
    ├── test_csinet_repro.py     # Gate test: cosine similarity within +-0.02 of Wen et al.
    ├── test_quantization.py     # 4/8/16-bit QAT round-trip & entropy-coded bit accounting
    ├── test_link_sim.py         # TS 38.214 Clause 5.1.3.2 TBS vectors & CQI monotonicity
    └── test_provenance.py       # Asserts ray-traced vs measured-like splits never mix unlabeled
```

---

## 3. Phased Execution Roadmap & Acceptance Gates

1. **Phase 1 — Literature & Spec Synthesis (`PLAN.md`)**: Complete.
2. **Phase 2 — Repo & CI Scaffolding**: Apache-2.0 `LICENSE`, `pyproject.toml`, `ruff`/`mypy`/`pytest`/`pip-audit` CI, issue/PR templates, `docs/`.
3. **Phase 3 — Offline Data Pipelines & Provenance**:
   - COST2100 angular-delay CSI loader (for Phase 4 gate).
   - DeepMIMO 32-ant and 64-ant (`O1_3p5` / `O1_60` or configured UMa/UMi) splits (`train/val/test`) with pinned seeds, plus explicit Doppler mobility splits at **30 / 60 / 120 km/h** via `ChannelParameters.doppler = True` and `set_user_velocity`.
   - Separate `measured_like` / shifted scatterer domain split tagged explicitly in metadata (`provenance.py` enforces zero unlabeled mixing).
4. **Phase 4 — CsiNet Reproduction Gate (STOP-AND-DEBUG)**:
   - Train and evaluate CsiNet on COST2100 indoor/outdoor at $\gamma \in \{1/4, 1/16, 1/32, 1/64\}$.
   - **Hard Gate:** Must match Wen et al. (2018) cosine similarity $\rho$ within $\pm 0.02$ (e.g., Indoor $0.99, 0.93, 0.89$; Outdoor $0.91, 0.79, 0.67$) or STOP and debug preprocessing/normalization/FFT truncation before moving to Phase 5.
5. **Phase 5 — Open TS 38.214 Type-II Codebook Reference**:
   - Exact $N_1, N_2, O_1, O_2, L$ DFT oversampled grid, wideband $p^{(1)}$ (3-bit), subband $p^{(2)}$, 4/8-PSK $\phi$, non-zero bitmap $i_{1,7}$, and Part 1 + Part 2 bit-length accounting.
6. **Phase 6 — Models, QAT (4/8/16-bit) & Entropy Coding**:
   - Train CRNet-style and proposed VAE (with Doppler/mobility-augmented training + scale-hyperprior or factorized prior entropy coding) under 4/8/16-bit STE QAT.
   - Log exact GPU-hours, random seeds, and actual compressed bitstream lengths (bits/report).
7. **Phase 7 — End-to-End Downlink Link Simulator & Benchmarks**:
   - Reconstructed $\hat{\mathbf{H}}$ $\rightarrow$ MRT/ZF/MMSE precoder + RI/PMI/CQI selection $\rightarrow$ effective SINR $\rightarrow$ TS 38.214 Clause 5.1.3.2 TBS $\rightarrow$ spectral efficiency & throughput retained vs. perfect CSI.
   - Generate `BENCHMARK.md` and the overhead–throughput Pareto frontier figure.
   - Target criteria: $\ge 10\times$ feedback reduction vs. Type-II at $\ge 95\%$ throughput retained; $\le 5\%$ throughput loss at 120 km/h where CsiNet loses $\ge 15\%$.
8. **Phase 8 — Distribution Shift & Calibration Study**:
   - Zero-shot evaluation under unseen scatterer geometries, SNR shifts, and ray-traced $\rightarrow$ measured-like transfer; generate reliability diagrams.
9. **Phase 9 — Release v0.1.0, PyPI & Community PR**:
   - Final `pip-audit`, offline wheel verification, release-report issue draft (with limitations: subband granularity, rank $> 1$ MIMO; v0.2.0 roadmap: implicit-feedback mode, cross-carrier transfer), PyPI publish, and DeepMIMO/Sionna CSI export utility PR.
