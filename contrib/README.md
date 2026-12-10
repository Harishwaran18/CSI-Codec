# Contributions to upstream projects

`deepmimo_csicodec_export.py` is the standalone exporter we maintain for a future
DeepMIMO / Sionna integration pull request. It is also importable as
`csicodec.data.export.export_csi_splits_npz`, and its output is what
`csicodec.data.deepmimo.load_deepmimo_export` consumes.

```bash
python contrib/deepmimo_csicodec_export.py \
    --scenario O1_3p5 --velocity-kmh 60 --n-samples 1024 --out data/O1_3p5_60kmh.npz
```

The archive contains the train/val/test angular-delay tensors, the held-out complex
spatial-frequency channels, and explicit `scenario`, `domain`, `carrier_hz`, `velocity_kmh`
and `seed` fields so provenance survives the round trip.

## Sionna RT

`sionna_csicodec_export.py` is the same exporter for [Sionna RT](https://nvlabs.github.io/sionna/)
channels. Sionna is an optional dependency; the script imports and runs without it.

```bash
# 1. Trace a scene (needs `pip install sionna`; the built-in scene is a 20 m x 20 m box)
python contrib/sionna_csicodec_export.py --scene --n-samples 512 --out data/sionna_rt.npz

# 2. Or reuse a CIR traced elsewhere: an .npz with
#    a   (n_samples, n_tx, n_paths) complex path coefficients
#    tau (n_samples, n_paths)       path delays in seconds
python contrib/sionna_csicodec_export.py --from-npz cir.npz --out data/sionna_rt.npz

# 3. Or check the pipeline without Sionna (deterministic three-path CIR)
python contrib/sionna_csicodec_export.py --synthetic --out /tmp/synthetic_rt.npz
```

`cir_to_csi()` turns ``(a, tau)`` into ``(n_samples, n_subcarriers, n_tx)`` CSI with
`h[f] = Σ_p a_p exp(-j 2π f τ_p)`, then calls the same `export_csi_splits_npz()` with
`domain="ray_traced"`. Run `--scene` without Sionna installed and the script exits with
code 2 and the install hint instead of a traceback.
