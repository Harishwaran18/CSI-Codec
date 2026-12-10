# TS 38.214 Type-II codebook reference

`csicodec.codebooks.TypeIICodebook` is a readable implementation of the enhanced Type-II
codebook of **3GPP TS 38.214 Clause 5.2.2.2.3** for rank 1 and rank 2. It exists so that
neural codecs have a standards-anchored baseline measured with the *same* channel data,
splits and link simulator.

```python
from csicodec.codebooks import TypeIICodebook, TypeIIConfig

codebook = TypeIICodebook(
    TypeIIConfig(n1=8, n2=4, o1=4, o2=4, num_beams_l=4, n_psk=8, n_subbands=8)
)
report = codebook.encode_channel(h_sf)          # h_sf: (n_subcarriers, n_ports)
precoder = codebook.decode_precoder(report)     # (n_subcarriers, n_layers, n_ports), unit norm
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

## Rank 2

Set `rank=2` in `TypeIIConfig` (readable as `config.n_layers` too) to report a dual-layer
precoder. Each layer carries its own
`i_1,1`/`i_1,2` beam selection, strongest coefficient, `i_1,7` bitmap and Part-2 payload, so
`TypeIIReport.layers` holds one `LayerReport` per layer and `bits_part1`/`bits_part2` are the
sum over layers.

| Field | Rank 1 | Rank 2 |
| :--- | :--- | :--- |
| Beam indices | `L` pairs, one set | `L` pairs **per layer** |
| Strongest coefficient | `⌈log2 2L⌉` bits | `⌈log2 2L⌉` bits per layer |
| Bitmap `i_1,7` | `2L − 1` bits | `2L − 1` bits per layer |
| Wideband amplitude | `3 (2L − 1)` bits | `3 (2L − 1)` bits per layer |
| Part 2 | `N_sb (k_1 (1 + log2 N_PSK))` | same, summed over layers |
| `decode_precoder()` | `(N_sc, 1, P)` | `(N_sc, 2, P)` |

Layer 1 is encoded greedily against the residual of layer 0:

```
w0 = decode(encode(h))
h1 = h - <h, w0> w0          # per subcarrier
w1 = decode(encode(h1))
```

This keeps the two precoders near-orthogonal without needing a joint search. Measured on a
64-port DeepMIMO channel, `mean |<w0, w1>|` is below `1e-3` and the second layer recovers
about 60 % of the residual beamforming gain:

```
rank=1  bits= 232  layer gains=[4.645]
rank=2  bits= 400  layer gains=[4.645 2.729]
```

Rank-2 reports use PMI header version 2, which adds a `rank` byte; version-1 payloads from
earlier releases are still readable.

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

- Rank 1 and 2; layers are encoded greedily (successive cancellation), not jointly.
- Subband granularity is fixed per codebook instance (no `csi-ReportConfig` binding yet).
- Amplitude/phase codebooks follow the tables above; the `i_1,4` beam-combination restriction
  of later releases is not modelled.
- The implementation is a *reference*: it favours readability over bit-exact 3GPP
  test-vector compliance, and every deviation is documented here.
