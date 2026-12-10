"""TransNet baseline (Cui et al., IEEE WCL 2022): patch tokens + multi-head self-attention.

The CSI image is split into ``patch x patch`` tokens, encoded by pre-norm transformer
blocks into ``latent_dim`` feedback symbols, and decoded by a mirrored stack that
reassembles the image with a pixel-shuffle head. No dependency beyond PyTorch.
"""

from __future__ import annotations

from torch import Tensor, nn


class _TransformerBlock(nn.Module):
    """Pre-norm multi-head self-attention plus a GELU feed-forward layer."""

    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, 2 * dim),
            nn.GELU(),
            nn.Linear(2 * dim, dim),
        )

    def forward(self, x: Tensor) -> Tensor:
        normed = self.norm1(x)
        attended, _ = self.attn(normed, normed, normed, need_weights=False)
        x = x + attended
        return x + self.mlp(self.norm2(x))


class TransNet(nn.Module):
    """Transformer CSI feedback autoencoder.

    Args:
        latent_dim: Number of feedback symbols ``M``.
        img_height: Angular-delay height (``n_delay``).
        img_width: Angular-delay width (``n_tx``).
        patch: Token side length; the image is split into ``patch x patch`` tokens.
        dim: Token embedding width (must be divisible by ``heads``).
        heads: Attention heads.
        depth: Number of encoder and decoder blocks.
    """

    def __init__(
        self,
        latent_dim: int = 128,
        img_height: int = 32,
        img_width: int = 32,
        patch: int = 4,
        dim: int = 32,
        heads: int = 4,
        depth: int = 2,
    ) -> None:
        super().__init__()
        if dim % heads:
            raise ValueError("dim must be divisible by heads.")
        self.latent_dim = latent_dim
        self.img_height = img_height
        self.img_width = img_width
        self.patch = patch
        self.dim = dim

        self.tokens_h = max(1, img_height // patch)
        self.tokens_w = max(1, img_width // patch)
        n_tokens = self.tokens_h * self.tokens_w

        self.patch_embed = nn.Conv2d(2, dim, patch, stride=patch)
        self.position = nn.Parameter(0.02 * Tensor(n_tokens, dim).normal_())

        self.encoder = nn.ModuleList(_TransformerBlock(dim, heads) for _ in range(depth))
        self.to_latent = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, latent_dim), nn.Tanh())

        self.from_latent = nn.Sequential(
            nn.Linear(latent_dim, n_tokens * dim),
            nn.GELU(),
        )
        self.decoder = nn.ModuleList(_TransformerBlock(dim, heads) for _ in range(depth))
        self.head_norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, 2 * patch * patch)
        self.shuffle = nn.PixelShuffle(patch)
        self.activate = nn.Sigmoid()

    def encode(self, x: Tensor) -> Tensor:
        """Encode ``(B, 2, H, W)`` CSI into ``(B, latent_dim)`` bounded symbols."""
        tokens = self.patch_embed(x).flatten(2).transpose(1, 2)
        tokens = tokens + self.position
        for block in self.encoder:
            tokens = block(tokens)
        return self.to_latent(tokens.mean(dim=1))

    def decode(self, z: Tensor) -> Tensor:
        """Decode ``(B, latent_dim)`` symbols back to ``(B, 2, H, W)`` in ``[0, 1]``."""
        batch = z.shape[0]
        tokens = self.from_latent(z).view(batch, self.tokens_h, self.tokens_w, self.dim)
        tokens = tokens.flatten(1, 2)
        for block in self.decoder:
            tokens = block(tokens)
        tokens = self.head(self.head_norm(tokens))
        grid = tokens.transpose(1, 2).reshape(
            batch, 2 * self.patch * self.patch, self.tokens_h, self.tokens_w
        )
        out = self.activate(self.shuffle(grid))
        if out.shape[-2:] != (self.img_height, self.img_width):
            out = nn.functional.interpolate(
                out, size=(self.img_height, self.img_width), mode="bilinear", align_corners=False
            )
        return out

    def forward(self, x: Tensor) -> Tensor:
        return self.decode(self.encode(x))

    def latent_shape(self, batch_size: int = 1) -> tuple[int, ...]:
        return (batch_size, self.latent_dim)
