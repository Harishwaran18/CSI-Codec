"""CRNet baseline (Lu et al., IEEE ICC 2020) with multi-resolution convolutions."""

from __future__ import annotations

from torch import Tensor, nn


def _mr_block(in_ch: int, out_ch: int) -> nn.Sequential:
    """Asymmetric multi-resolution block: ``1x9/9x1`` then ``1x5/5x1`` kernels."""
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, (1, 9), padding=(0, 4)),
        nn.Conv2d(out_ch, out_ch, (9, 1), padding=(4, 0)),
        nn.BatchNorm2d(out_ch),
        nn.LeakyReLU(0.3, inplace=True),
        nn.Conv2d(out_ch, out_ch, (1, 5), padding=(0, 2)),
        nn.Conv2d(out_ch, out_ch, (5, 1), padding=(2, 0)),
        nn.BatchNorm2d(out_ch),
        nn.LeakyReLU(0.3, inplace=True),
    )


class CRNet(nn.Module):
    """Convolutional residual network for CSI feedback with a cosine LR schedule."""

    def __init__(self, latent_dim: int = 128, img_height: int = 32, img_width: int = 32) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.img_height = img_height
        self.img_width = img_width

        self.encoder = nn.Sequential(
            nn.Conv2d(2, 16, 3, stride=2, padding=1),
            nn.LeakyReLU(0.3, inplace=True),
            _mr_block(16, 16),
            nn.AvgPool2d(2),
            nn.Conv2d(16, 32, 3, stride=2, padding=1),
            nn.LeakyReLU(0.3, inplace=True),
            _mr_block(32, 32),
        )
        self.to_latent = nn.Sequential(
            nn.AdaptiveAvgPool2d(4),
            nn.Flatten(),
            nn.Linear(32 * 4 * 4, latent_dim),
            nn.Tanh(),
        )
        self.from_latent = nn.Sequential(
            nn.Linear(latent_dim, 32 * 4 * 4),
            nn.LeakyReLU(0.3, inplace=True),
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(32, 32, 3, stride=2, padding=1, output_padding=1),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.3, inplace=True),
            _mr_block(32, 32),
            nn.ConvTranspose2d(32, 16, 3, stride=2, padding=1, output_padding=1),
            nn.BatchNorm2d(16),
            nn.LeakyReLU(0.3, inplace=True),
            _mr_block(16, 16),
            nn.ConvTranspose2d(16, 8, 3, stride=2, padding=1, output_padding=1),
            nn.LeakyReLU(0.3, inplace=True),
            nn.Conv2d(8, 2, 3, padding=1),
            nn.Sigmoid(),
        )

    def encode(self, x: Tensor) -> Tensor:
        return self.to_latent(self.encoder(x))

    def decode(self, z: Tensor) -> Tensor:
        h = self.from_latent(z).view(-1, 32, 4, 4)
        out = self.decoder(h)
        if out.shape[-2:] != (self.img_height, self.img_width):
            out = nn.functional.interpolate(
                out, size=(self.img_height, self.img_width), mode="bilinear", align_corners=False
            )
        return out

    def forward(self, x: Tensor) -> Tensor:
        return self.decode(self.encode(x))

    def latent_shape(self, batch_size: int = 1) -> tuple[int, ...]:
        return (batch_size, self.latent_dim)

    def extra_repr(self) -> str:
        return f"latent_dim={self.latent_dim}, input=({self.img_height}, {self.img_width})"
