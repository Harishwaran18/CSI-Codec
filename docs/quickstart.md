# Quickstart

## Install

```bash
pip install -e ".[dev,viz]"     # from a clone
# or, once published:
pip install csicodec
```

`csicodec` needs Python 3.10+, NumPy, SciPy and PyTorch. DeepMIMO and matplotlib are
optional extras (`[data]`, `[viz]`).

## First bitstream

```python
import numpy as np
from csicodec import CSICodec

codec = CSICodec.load("vae-8bit")                 # deterministic reference weights
h = np.random.default_rng(42).uniform(0, 1, size=(4, 2, 32, 32)).astype(np.float32)

bitstream, bits_per_report = codec.compress_bits(h)
h_hat = codec.decompress_bits(bitstream, shape=h.shape)

print(f"{bits_per_report:.0f} bits/report, reconstruction {h_hat.shape}")
```

`bits_per_report` counts the quantized latent payload only (the container header holds
preset/shape metadata that a real system configures via RRC signalling).

## Presets

| Preset | Codec | Latent | Notes |
| :--- | :--- | :--- | :--- |
| `type2-nr` | TS 38.214 Type-II (L=4, 8-PSK) | PMI fields | Analytic codebook, bit-exact packing |
| `csinet-8bit` | CsiNet (Wen et al., 2018) | 128 symbols | Reproduction baseline |
| `crnet-8bit` | CRNet (Lu et al., 2020) | 128 symbols | Multi-resolution baseline |
| `transnet-8bit` | TransNet (Cui et al., 2022) | 128 symbols | Patch-token transformer baseline |
| `vae-4bit` | Mobility-robust VAE | 256 symbols | 4-bit QAT |
| `vae-8bit` | Mobility-robust VAE | 256 symbols | 8-bit QAT |
| `vae-16bit` | Mobility-robust VAE | 256 symbols | 16-bit QAT |

```bash
csicodec info
```

## Train and evaluate

```bash
# 20 QAT epochs on a deterministic DeepMIMO-style suite
csicodec train --preset vae-8bit --epochs 20

# Zero-shot mobility / shift evaluation
csicodec evaluate --preset vae-8bit --checkpoint checkpoints/vae-8bit.pt

# Full overhead-throughput benchmark (regenerates BENCHMARK.md)
csicodec benchmark --write-markdown
```

## Reproduce the benchmark

```bash
csicodec benchmark --n-train 512 --n-val 64 --n-test 32 --train-epochs 20 \
  --seed 42 --write-markdown
```

Artifacts land in `artifacts/`: `benchmark.json`, `pareto_frontier.png` and the regenerated
`BENCHMARK.md`.

## Export channels for offline use

```bash
csicodec export --out data/deepmimo_demo.npz --n-samples 256
```

The archive carries the scenario, carrier frequency, UE velocity, split seed and an explicit
provenance tag, so it can be loaded back without ambiguity:

```python
from csicodec.data.deepmimo import load_deepmimo_export

bundles = load_deepmimo_export("data/deepmimo_demo.npz")
print(bundles["test"].domain)      # ChannelDomain.RAY_TRACED
```

### Bring your own ray tracer

`contrib/sionna_csicodec_export.py` converts [Sionna RT](https://nvlabs.github.io/sionna/)
paths into the same archive, so a scene you traced on a GPU box feeds straight into the
benchmark:

```bash
pip install sionna                                        # optional, ~1 GB with TensorFlow
python contrib/sionna_csicodec_export.py --scene --n-samples 512 --out data/sionna_rt.npz
python contrib/sionna_csicodec_export.py --from-npz cir.npz --out data/sionna_rt.npz
python contrib/sionna_csicodec_export.py --synthetic --out /tmp/sionna_rt.npz   # no Sionna
```

The result loads with `load_deepmimo_export()` and is tagged `domain="ray_traced"`, so the
provenance guard accepts it and `csicodec benchmark --data data/sionna_rt.npz` reports your
scene instead of the built-in generator.
