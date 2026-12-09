"""CsiNet baseline (Wen et al., IEEE WCL 2018) and the reproduction gate."""

from __future__ import annotations

from dataclasses import dataclass

from torch import Tensor, nn

#: Published cosine similarity of CsiNet on COST2100 (Wen et al., 2018, Table II).
CSINET_PUBLISHED_COSINE: dict[str, dict[str, float]] = {
    "indoor": {"1/4": 0.99, "1/16": 0.93, "1/32": 0.89, "1/64": 0.86},
    "outdoor": {"1/4": 0.91, "1/16": 0.79, "1/32": 0.67, "1/64": 0.60},
}


@dataclass(frozen=True)
class GateResult:
    """Outcome of the Phase 4 CsiNet reproduction gate."""

    scenario: str
    compression_ratio: str
    reproduced: float
    published: float
    tolerance: float

    @property
    def delta(self) -> float:
        return abs(self.reproduced - self.published)

    @property
    def passed(self) -> bool:
        return self.delta <= self.tolerance

    def __str__(self) -> str:
        verdict = "PASS" if self.passed else "FAIL"
        return (
            f"[{verdict}] CsiNet {self.scenario} gamma={self.compression_ratio}: "
            f"rho={self.reproduced:.4f} vs published {self.published:.4f} "
            f"(|delta|={self.delta:.4f} <= {self.tolerance:.2f})"
        )


def verify_csinet_gate(
    scenario: str,
    compression_ratio: str,
    reproduced_cosine: float,
    tolerance: float = 0.02,
) -> GateResult:
    """Compare a reproduced cosine similarity against the published value.

    Raises:
        KeyError: if the scenario or compression ratio is not tabulated.
    """
    key = scenario.lower()
    ratio = compression_ratio.strip()
    if key not in CSINET_PUBLISHED_COSINE:
        raise KeyError(f"scenario must be one of {sorted(CSINET_PUBLISHED_COSINE)}")
    if ratio not in CSINET_PUBLISHED_COSINE[key]:
        raise KeyError(f"compression_ratio must be one of {sorted(CSINET_PUBLISHED_COSINE[key])}")
    return GateResult(
        scenario=key,
        compression_ratio=ratio,
        reproduced=float(reproduced_cosine),
        published=CSINET_PUBLISHED_COSINE[key][ratio],
        tolerance=float(tolerance),
    )


def _conv_block(in_ch: int, out_ch: int, stride: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1),
        nn.BatchNorm2d(out_ch),
        nn.LeakyReLU(0.3, inplace=True),
    )


class RefineNet(nn.Module):
    """Three-layer residual refinement head from Wen et al. (2018)."""

    def __init__(self, channels: int = 16) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.BatchNorm2d(channels),
            nn.LeakyReLU(0.3, inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.BatchNorm2d(channels),
            nn.LeakyReLU(0.3, inplace=True),
        )

    def forward(self, x: Tensor) -> Tensor:
        return x + self.body(x)


class CsiNet(nn.Module):
    """CsiNet encoder/decoder for real/imaginary angular-delay CSI.

    Args:
        latent_dim: Number of feedback symbols ``M`` (``M = 2 N_c N_t / gamma``).
        img_height: Angular-delay height (``n_delay``).
        img_width: Angular-delay width (``n_tx``).
    """

    def __init__(self, latent_dim: int = 128, img_height: int = 32, img_width: int = 32) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.img_height = img_height
        self.img_width = img_width
        self.encoder = nn.Sequential(
            _conv_block(2, 16, stride=2),
            _conv_block(16, 8, stride=2),
            _conv_block(8, 4, stride=2),
        )
        self.to_latent = nn.Sequential(
            nn.Flatten(),
            nn.Linear(4 * 4 * 4, latent_dim),
            nn.Tanh(),
        )
        self.from_latent = nn.Sequential(
            nn.Linear(latent_dim, 64 * 4 * 4),
            nn.LeakyReLU(0.3, inplace=True),
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(64, 32, 3, stride=2, padding=1, output_padding=1),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.3, inplace=True),
            RefineNet(32),
            nn.ConvTranspose2d(32, 16, 3, stride=2, padding=1, output_padding=1),
            nn.BatchNorm2d(16),
            nn.LeakyReLU(0.3, inplace=True),
            RefineNet(16),
            nn.Conv2d(16, 2, 3, padding=1),
            nn.Sigmoid(),
        )

    def encode(self, x: Tensor) -> Tensor:
        """Encode ``(B, 2, H, W)`` CSI into ``(B, latent_dim)`` bounded symbols."""
        return self.to_latent(self.encoder(x))

    def decode(self, z: Tensor) -> Tensor:
        """Decode ``(B, latent_dim)`` symbols back to ``(B, 2, H, W)`` in ``[0, 1]``."""
        h = self.from_latent(z).view(-1, 64, 4, 4)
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
