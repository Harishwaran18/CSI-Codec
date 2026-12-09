"""Mobility-robust variational CSI codec with a quantized factorized latent."""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn.utils.parametrizations import spectral_norm


def _sn_conv(in_ch: int, out_ch: int, stride: int = 1) -> nn.Sequential:
    return nn.Sequential(
        spectral_norm(nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1)),
        nn.BatchNorm2d(out_ch),
        nn.LeakyReLU(0.3, inplace=True),
    )


class MobilityRobustVAE(nn.Module):
    """Multi-scale spectral-normalised VAE for mobility-robust CSI feedback.

    The encoder is spectrally normalised to suppress sensitivity to Doppler /
    angular-spread shift; the latent is a factorized Gaussian that is quantized
    with :class:`~csicodec.models.quantization.UniformQATQuantizer` at 4/8/16 bits
    and serialised with an adaptive arithmetic coder.

    Args:
        latent_channels: Latent channels of the ``4x4`` bottleneck.
        latent_dim: Flattened latent size (defaults to ``16 * 4 * 4``).
    """

    def __init__(
        self,
        latent_channels: int = 16,
        latent_dim: int | None = None,
        img_height: int = 32,
        img_width: int = 32,
    ) -> None:
        super().__init__()
        self.latent_channels = latent_channels
        self.img_height = img_height
        self.img_width = img_width
        self.latent_size = (latent_channels, 4, 4)
        self.latent_dim = latent_dim if latent_dim is not None else latent_channels * 16

        self.encoder = nn.Sequential(
            _sn_conv(2, 32, stride=2),
            _sn_conv(32, 64, stride=2),
            _sn_conv(64, 64, stride=2),
            spectral_norm(nn.Conv2d(64, 2 * latent_channels, 1)),
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(latent_channels, 64, 3, stride=2, padding=1, output_padding=1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.3, inplace=True),
            nn.ConvTranspose2d(64, 32, 3, stride=2, padding=1, output_padding=1),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.3, inplace=True),
            nn.ConvTranspose2d(32, 16, 3, stride=2, padding=1, output_padding=1),
            nn.BatchNorm2d(16),
            nn.LeakyReLU(0.3, inplace=True),
            nn.Conv2d(16, 2, 3, padding=1),
            nn.Sigmoid(),
        )

    def encode_distribution(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """Return ``(mu, logvar)`` of shape ``(B, latent_channels, 4, 4)``."""
        h = self.encoder(x)
        mu, logvar = torch.chunk(h, 2, dim=1)
        return torch.tanh(mu), torch.clamp(logvar, -8.0, 4.0)

    def encode(self, x: Tensor) -> Tensor:
        """Deterministic encode (posterior mean) used for entropy coding."""
        mu, _ = self.encode_distribution(x)
        return mu

    def decode(self, z: Tensor) -> Tensor:
        """Decode ``(B, latent_channels, 4, 4)`` latents into ``(B, 2, H, W)`` in ``[0, 1]``."""
        out = self.decoder(z)
        if out.shape[-2:] != (self.img_height, self.img_width):
            out = nn.functional.interpolate(
                out, size=(self.img_height, self.img_width), mode="bilinear", align_corners=False
            )
        return out

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        mu, logvar = self.encode_distribution(x)
        z = mu if not self.training else mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        return self.decode(z), mu, logvar

    def latent_shape(self, batch_size: int = 1) -> tuple[int, ...]:
        return (batch_size, *self.latent_size)

    def extra_repr(self) -> str:
        return f"latent_size={self.latent_size}, input=({self.img_height}, {self.img_width})"
