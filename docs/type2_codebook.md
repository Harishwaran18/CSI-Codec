# TS 38.214 Type-II codebook reference

`csicodec.codebooks.TypeIICodebook` is a readable implementation of the enhanced Type-II
codebook of **3GPP TS 38.214 Clause 5.2.2.2.3** (rank-1). It exists so that neural codecs have
a standards-anchored baseline measured with the *same* channel data, splits and link
simulator.

```python
from csicodec.codebooks import TypeIICodebook, TypeIIConfig

codebook = TypeIICodebook(
    TypeIIConfig(n1=8, n2=4, o1=4, o2=4, num_beams_l=4, n_psk=8, n_subbands=8)
)
report = codebook.encode_channel(h_sf)          # h_sf: (n_subcarriers, n_ports)
precoder = codebook.decode_precoder(report)     # (n_subcarriers, n_ports), unit norm
print(report.beam_indices, report.bits_part1, report.bits_part2, report.bits_total)
```

## Antenna geometry

| Symbol | Meaning | Default |
| :--- | :--- | :--- |
| `N1`, `N2` | Vertical / horizontal ports per polarisation | 8, 4 |
| `O1`, `O2` | Beam oversampling factors | 4, 4 |
| `P_CSI-RS` | `2 * N1 * N2` ports | 64 |
| `L` | Shared spatial beams | 4 |
| `N_PSK` | Phase alphabet | 8 |

Ports are ordered `[pol 0 spatial..., pol 1 spatial...]` with spatial index `i1 * N2 + i2`,
matching the 3GPP antenna-port numbering used by the generator in
`csicodec.data.deepmimo`.

## Beam grid

Beams come from an oversampled 2D DFT grid:

```
v_{l,m} = v_l ⊗ h_m
v_l[i]  = exp(j 2π l i / (N1 O1)) / sqrt(N1)
h_m[j]  = exp(j 2π m j / (N2 O2)) / sqrt(N2)
```

The grid has `N1·O1 × N2·O2` entries. Beam selection keeps the `L` strongest beams shared by
both polarisations, i.e. `2L` complex coefficients per subband.

## Reported fields

| Field | Symbol | Bits | Notes |
| :--- | :--- | :--- | :--- |
| Beam index, dimension 1 | `i_1,1` | `ceil(log2(N1·O1))` | 5 bits for 8×4 |
| Beam index, dimension 2 | `i_1,2` | `ceil(log2(N2·O2))` | 4 bits for 4×4 |
| Strongest coefficient | `i_1,3` | `ceil(log2(2L))` | 3 bits for L=4 |
| Non-zero bitmap | `i_1,7` | `2L - 1` | strongest coefficient omitted |
| Wideband amplitude | `p^(1)` | 3 bits × (2L−1) | Table 5.2.2.2.3-2 |
| Subband amplitude | `p^(2)` | 1 bit × (2L−1) × N_sb | Table 5.2.2.2.3-3 |
| Phase | `φ` | `log2(N_PSK)` × (2L−1) × N_sb | 4-PSK or 8-PSK |

Amplitude alphabets:

```
p^(1) ∈ {1, 1/√2, 1/2, 1/(2√2), 1/4, 1/(4√2), 1/8, 0}      (3 bits)
p^(2) ∈ {1, 1/2}                                             (1 bit)
```

The strongest coefficient is normalised to 1 and therefore carries no amplitude or phase
payload; zero-amplitude coefficients are masked by `i_1,7` so they consume no Part-2 bits.
`TypeIIReport` exposes `bits_part1`, `bits_part2` and `bits_total` computed from the quantized
fields — nothing is estimated.

For the default configuration (L=4, 8-PSK, 8 subbands) a report costs roughly **216 bits**
including Part 1; the exact value depends on how many coefficients the bitmap marks as
non-zero and is printed by `csicodec benchmark`.

## Encoding steps

1. Split the channel into polarisations and reshape to `(n_subcarriers, 2, N1, N2)`.
2. Project onto the DFT beam grid and accumulate power per `(l, m)` beam pair.
3. Select the `L` strongest beams shared across polarisations.
4. Per subband, form the `2L` coefficients, pick the strongest, and quantise the rest with
   the wideband/subband amplitude codebooks and the PSK phase codebook.
5. Pack the fields into Part 1 and Part 2 payloads with `pack_report()`.

## Decoding

`decode_precoder()` rebuilds `W = [p^(1) p^(2) e^{jφ} v]` per subband and normalises each
column, so the returned precoder has unit-norm rows and can be fed directly to the link
simulator.

## Conformance notes and limitations

- Rank-1 only; multi-layer reporting is on the [roadmap](../ROADMAP.md).
- Subband granularity is fixed per codebook instance (no `csi-ReportConfig` binding yet).
- Amplitude/phase codebooks follow the tables above; the `i_1,4` beam-combination restriction
  of later releases is not modelled.
- The implementation is a *reference*: it favours readability over bit-exact 3GPP
  test-vector compliance, and every deviation is documented here.
