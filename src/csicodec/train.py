"""Quantization-aware training utilities for the neural CSI codecs."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from csicodec.api import CSICodec, NeuralCodecModule
from csicodec.data.preprocessing import standardize, standardize_with
from csicodec.data.provenance import CSIDatasetBundle
from csicodec.models.quantization import UniformQATQuantizer
from csicodec.models.vae import MobilityRobustVAE


@dataclass
class TrainConfig:
    """Training hyper-parameters (all defaults are offline-safe)."""

    epochs: int = 10
    batch_size: int = 32
    learning_rate: float = 1e-3
    weight_decay: float = 0.0
    beta_kl: float = 1e-3
    seed: int = 42
    device: str = "cpu"
    cosine_schedule: bool = True


@dataclass
class TrainHistory:
    """Per-epoch losses plus the run metadata."""

    train_loss: list[float] = field(default_factory=list)
    val_loss: list[float] = field(default_factory=list)
    config: TrainConfig | None = None
    preset: str = ""
    bit_width: int | None = None

    def to_dict(self) -> dict:
        return {
            "preset": self.preset,
            "bit_width": self.bit_width,
            "epochs": len(self.train_loss),
            "train_loss": self.train_loss,
            "val_loss": self.val_loss,
        }


def normalize_bundle(
    bundle: CSIDatasetBundle, reference: CSIDatasetBundle | None = None
) -> tuple[np.ndarray, dict]:
    """Standardise a bundle with ``reference`` statistics (defaults to itself)."""
    source = bundle if reference is None else reference
    _, metadata = standardize(source.samples)
    return standardize_with(bundle.samples, metadata), metadata


def _vae_loss(
    model: MobilityRobustVAE,
    batch: torch.Tensor,
    quantizer: UniformQATQuantizer | None,
    beta: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    mu, logvar = model.encode_distribution(batch)
    std = torch.exp(0.5 * logvar)
    latent = mu + torch.randn_like(std) * std
    quantized = quantizer(latent) if quantizer is not None else latent
    reconstruction = model.decode(quantized)
    recon_loss = torch.mean((reconstruction - batch) ** 2)
    kl = -0.5 * torch.mean(1.0 + logvar - mu**2 - torch.exp(logvar))
    return recon_loss + beta * kl, recon_loss.detach(), kl.detach()


def _autoencoder_loss(
    model: NeuralCodecModule, batch: torch.Tensor, quantizer: UniformQATQuantizer | None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    latent = model.encode(batch)
    quantized = quantizer(latent) if quantizer is not None else latent
    reconstruction = model.decode(quantized)
    recon_loss = torch.mean((reconstruction - batch) ** 2)
    return recon_loss, recon_loss.detach(), torch.zeros((), device=batch.device)


def train_codec(
    codec: CSICodec,
    bundles: dict[str, CSIDatasetBundle],
    config: TrainConfig | None = None,
    reference_split: str = "train",
) -> TrainHistory:
    """Train a neural preset with straight-through quantized latents."""
    config = TrainConfig() if config is None else config
    if codec.model is None:
        raise ValueError("Type-II codecs are not trained; only neural presets are supported.")

    torch.manual_seed(config.seed)
    model = codec.model.to(config.device)
    model.train()
    optimiser = torch.optim.Adam(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    scheduler = None
    if config.cosine_schedule:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimiser, T_max=max(1, config.epochs)
        )

    train_x, _ = normalize_bundle(bundles["train"], bundles[reference_split])
    train_tensor = torch.from_numpy(train_x)
    val_tensor = None
    if "val" in bundles:
        val_x, _ = normalize_bundle(bundles["val"], bundles[reference_split])
        val_tensor = torch.from_numpy(val_x).to(config.device)

    vae_model = model if isinstance(model, MobilityRobustVAE) else None
    history = TrainHistory(config=config, preset=codec.name, bit_width=codec.bit_width)
    generator = torch.Generator().manual_seed(config.seed)

    for _epoch in range(config.epochs):
        permutation = torch.randperm(len(train_tensor), generator=generator)
        epoch_loss = 0.0
        n_batches = 0
        for start in range(0, len(train_tensor), config.batch_size):
            indices = permutation[start : start + config.batch_size]
            batch = train_tensor[indices].to(config.device)
            optimiser.zero_grad(set_to_none=True)
            if vae_model is not None:
                loss, _, _ = _vae_loss(vae_model, batch, codec.quantizer, config.beta_kl)
            else:
                loss, _, _ = _autoencoder_loss(model, batch, codec.quantizer)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimiser.step()
            epoch_loss += float(loss.detach())
            n_batches += 1
        history.train_loss.append(epoch_loss / max(1, n_batches))

        if val_tensor is not None:
            model.eval()
            with torch.no_grad():
                if vae_model is not None:
                    val_loss, _, _ = _vae_loss(
                        vae_model, val_tensor, codec.quantizer, config.beta_kl
                    )
                else:
                    val_loss, _, _ = _autoencoder_loss(model, val_tensor, codec.quantizer)
            history.val_loss.append(float(val_loss))
            model.train()

        if scheduler is not None:
            scheduler.step()

    model.eval()
    return history
