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
