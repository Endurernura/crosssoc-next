"""Component ablations of the complete NEXT model.

The ablation suite covers exactly the four changes reported in the paper:

    full              unmodified NEXT, same-budget reference
    linear_patch20    overlapping CNN tokenizer -> shared 20-band affine patches
    no_bandnorm       input per-band BatchNorm -> identity
    no_token_mixer    remove the four token-mixing residual branches
    no_schedule_clip  joint removal of warm-up/cosine decay and gradient clipping

Every factory first builds the complete NEXT model and then modifies it, so the
shared parameters keep the same initialized values as the reference model for a
given seed.
"""
import torch
from torch import nn
from model.next import build_next

VARIANTS = ("full", "linear_patch20", "no_bandnorm", "no_token_mixer", "no_schedule_clip")

DEFINITIONS = {
    "full": "Unmodified NEXT, same-budget reference.",
    "linear_patch20": "Replace the overlapping CNN with shared 20-band affine patches; retain BandNorm.",
    "no_bandnorm": "Remove input per-band BatchNorm only; keep block LayerNorm.",
    "no_token_mixer": "Remove all four token-mixing residual branches and their pre-LayerNorm.",
    "no_schedule_clip": "Jointly remove warm-up/cosine decay and clipping; constant AdamW 3e-4.",
}


class LinearPatch20(nn.Module):
    """Shared affine projection of non-overlapping 20-band patches."""

    def __init__(self, band_norm: nn.Module, d_model: int = 128):
        super().__init__()
        self.band_norm = band_norm
        self.n_tokens = 210
        self.proj = nn.Linear(20, d_model)
        nn.init.trunc_normal_(self.proj.weight, std=0.01)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x):
        return self.proj(self.band_norm(x).reshape(x.shape[0], self.n_tokens, 20))


def build(variant: str = "full"):
    if variant not in VARIANTS:
        raise ValueError(f"Unknown ablation {variant}; choose {VARIANTS}")
    model = build_next()
    if variant == "linear_patch20":
        model.patch_embed = LinearPatch20(model.patch_embed.band_norm)
    elif variant == "no_bandnorm":
        model.patch_embed.band_norm = nn.Identity()
    elif variant == "no_token_mixer":
        for block in model.blocks:
            del block["token_mixer"]
            del block["norm1"]
    return model


def training_flags(variant: str) -> dict:
    if variant not in VARIANTS:
        raise ValueError(variant)
    joint = variant == "no_schedule_clip"
    return dict(use_schedule=not joint, use_clip=not joint)
