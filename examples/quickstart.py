"""End-to-end CSI compression demo: bitstream size, fidelity and link throughput.

Run with::

    python examples/quickstart.py
"""

from __future__ import annotations

from csicodec import CSICodec
from csicodec.data.deepmimo import DeepMIMOConfig, build_deepmimo_suite
from csicodec.data.preprocessing import destandardize, ri_to_complex, standardize, standardize_with
from csicodec.eval.metrics import cosine_similarity, nmse_db
from csicodec.sim.downlink import LinkConfig, evaluate_downlink_link


def main() -> None:
    cfg = DeepMIMOConfig(n_tx=32, n_subcarriers=64, n_delay=32, seed=42)
    bundles, _ = build_deepmimo_suite(cfg, n_train=32, n_val=8, n_test=16, seed=42)
    _, metadata = standardize(bundles["train"].samples)
    test = standardize_with(bundles["test"].samples, metadata)
    raw_test = destandardize(test, metadata)

    link_cfg = LinkConfig(snr_db=10.0)
    h_true = ri_to_complex(raw_test)
    perfect = evaluate_downlink_link(h_true, h_true, cfg=link_cfg)

    print(f"{'codec':<14}{'bits/report':>12}{'NMSE (dB)':>12}{'cosine':>9}{'retained':>10}")
    for preset in ("type2-nr", "csinet-8bit", "vae-8bit"):
        codec = CSICodec.load(preset, img_height=cfg.n_delay, img_width=cfg.n_tx, seed=42)
        bitstream, bits_per_report = codec.compress_bits(test)
        reconstruction = codec.decompress_bits(bitstream, shape=test.shape)
        raw_reconstruction = destandardize(reconstruction, metadata)
        link = evaluate_downlink_link(h_true, ri_to_complex(raw_reconstruction), cfg=link_cfg)
        retained = 100.0 * link.spectral_efficiency_bps_hz / perfect.spectral_efficiency_bps_hz
        print(
            f"{preset:<14}{bits_per_report:>12.0f}{nmse_db(raw_test, raw_reconstruction):>12.2f}"
            f"{cosine_similarity(raw_test, raw_reconstruction):>9.3f}{retained:>9.1f}%"
        )


if __name__ == "__main__":
    main()
