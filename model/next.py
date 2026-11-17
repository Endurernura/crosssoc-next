"""CrossSOC NEXT: convolutional encoder, bi-channel mixer, scalar SOC head.

4,200 bands -> 210 tokens x 128 features -> four BCM blocks -> scalar SOC.
The head is a plain scalar regression head (256 -> 128 -> 1); predictions are
returned in standardized SOC units, see ``predict_soc`` for g/kg.
"""
from typing import Tuple

import torch
from torch import nn

N_BANDS = 4200
BANDS_PER_TOKEN = 20
N_TOKENS = N_BANDS // BANDS_PER_TOKEN      # 210
D_MODEL = 128
N_BLOCKS = 4


class CNNPreEncoder(nn.Module):
    """Per-band BatchNorm followed by overlapping 1-D convolutions.

    The convolutions use kernels 31/7/5 with stride 20/1/1 and paddings
    15/3/2, giving 210 tokens with a 231-band receptive field:
    31 + (7 - 1) * 20 + (5 - 1) * 20 = 231.
    """

    def __init__(
        self,
        n_bands: int = N_BANDS,
        bands_per_token: int = BANDS_PER_TOKEN,
        d_model: int = D_MODEL,
        hidden_dims: Tuple[int, int] = (32, 64),
        kernels: Tuple[int, int, int] = (31, 7, 5),
        band_norm: bool = True,
    ):
        super().__init__()
        self.n_tokens = n_bands // bands_per_token
        c1, c2 = hidden_dims
        k1, k2, k3 = kernels
        p1, p2, p3 = k1 // 2, k2 // 2, k3 // 2
        got = (n_bands + 2 * p1 - k1) // bands_per_token + 1
        if got != self.n_tokens:
            raise ValueError(f"cnn tokenizer yields {got} tokens, expected {self.n_tokens}")
        self.bands_per_token = bands_per_token
        self.band_norm = nn.BatchNorm1d(n_bands) if band_norm else nn.Identity()
        self.conv = nn.Sequential(
            nn.Conv1d(1, c1, k1, stride=bands_per_token, padding=p1),
            nn.GELU(),
            nn.Conv1d(c1, c2, k2, stride=1, padding=p2),
            nn.GELU(),
            nn.Conv1d(c2, d_model, k3, stride=1, padding=p3),
        )

    def forward(self, spectra: torch.Tensor) -> torch.Tensor:
        x = self.band_norm(spectra)                # (B, n_bands): per-band normalization
        x = x.unsqueeze(1)                         # (B, 1, n_bands)
        return self.conv(x).transpose(1, 2)        # (B, n_tokens, d_model)


class TokenMixer(nn.Module):
    """Depthwise-separable convolution over the ordered token axis.

    A depthwise convolution with width 3 runs along the sequence of tokens,
    applied separately to every feature channel. A pointwise convolution of
    width 1 then mixes the feature channels. No activation is inserted between
    the two steps.
    """

    def __init__(self, d_model: int = D_MODEL):
        super().__init__()
        self.depth = nn.Conv1d(d_model, d_model, 3, padding=1, groups=d_model)
        self.point = nn.Conv1d(d_model, d_model, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.point(self.depth(x.transpose(1, 2))).transpose(1, 2)


class Mlp(nn.Module):
    """Two-layer feature MLP with a single GELU between the linear layers."""

    def __init__(self, width: int = D_MODEL, ratio: float = 1.0):
        super().__init__()
        hidden = int(width * ratio)
        self.fc1 = nn.Linear(width, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class NEXT(nn.Module):
    """4200 bands -> 210 x 128 features -> 4 mixers -> scalar SOC output."""

    def __init__(self, d_model: int = D_MODEL, n_blocks: int = N_BLOCKS,
                 band_norm: bool = True):
        super().__init__()
        self.patch_embed = CNNPreEncoder(n_bands=N_BANDS, bands_per_token=BANDS_PER_TOKEN,
                                        d_model=d_model, band_norm=band_norm)
        self.pos_embed = nn.Parameter(torch.zeros(1, N_TOKENS, d_model))
        self.blocks = nn.ModuleList([
            nn.ModuleDict({"norm1": nn.LayerNorm(d_model),
                           "token_mixer": TokenMixer(d_model),
                           "norm2": nn.LayerNorm(d_model),
                           "mlp": Mlp(d_model)})
            for _ in range(n_blocks)])
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(nn.Linear(2 * d_model, d_model), nn.GELU(),
                                  nn.Linear(d_model, 1))
        self._init_weights()

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.trunc_normal_(module.weight, std=0.01)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Conv1d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.zeros_(module.bias)
                nn.init.ones_(module.weight)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 2 or x.shape[1] != N_BANDS:
            raise ValueError(f"NEXT expects a [batch,{N_BANDS}] spectrum tensor")
        x = self.patch_embed(x) + self.pos_embed
        for block in self.blocks:
            if "token_mixer" in block:
                x = x + block["token_mixer"](block["norm1"](x))
            if "mlp" in block:
                x = x + block["mlp"](block["norm2"](x))
        return self.norm(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return standardized SOC with shape (batch,)."""
        h = self.forward_features(x)
        pooled = torch.cat([h.mean(dim=1), h.amax(dim=1)], dim=-1)   # (B, 2 * d_model)
        return self.head(pooled).squeeze(-1)


def build_next(**kwargs) -> NEXT:
    return NEXT(**kwargs)


def predict_soc(model: NEXT, spectra: torch.Tensor, mean: float, std: float) -> torch.Tensor:
    """Map standardized predictions back to g/kg."""
    return model(spectra) * std + mean
