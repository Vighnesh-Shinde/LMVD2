"""Audio and visual encoders.

Both branches are trainable end-to-end and produce token sequences of the same
width so the fusion module can attend across them.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    """Standard sinusoidal positions, added to a (B, T, D) sequence."""

    def __init__(self, d_model: int, max_len: int = 4096):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len, dtype=torch.float).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2).float()
                        * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div[: pe[:, 1::2].shape[1]])
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x):
        return x + self.pe[:, : x.size(1)]


class InputAdapter(nn.Module):
    """Lightweight projection from the real on-disk feature width to d_model.

    This is the only new component in front of the transformer: it exists so the
    transformer's internal architecture never has to know that LMVD ships 185-d
    visual frames. Per-feature LayerNorm first, because the blocks live on wildly
    different scales (AU intensity 0-5, binary flags 0/1, normalised landmarks
    ~1e-1, head translation in mm).
    """

    def __init__(self, in_dim: int, d_model: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )

    def forward(self, x):
        return self.net(x)


class PatchTokenizer(nn.Module):
    """Collapse `patch` consecutive timesteps into one token.

    915 visual steps is far too long for full self-attention on this budget, and
    depression cues are slow (psychomotor retardation, sustained flat affect), so
    fine temporal resolution is not where the signal lives. Strided Conv1d over
    time gives a learned pooling instead of naive subsampling.
    """

    def __init__(self, d_model: int, patch: int):
        super().__init__()
        self.patch = patch
        self.proj = nn.Conv1d(d_model, d_model, kernel_size=patch, stride=patch)

    def forward(self, x, mask=None):
        # x (B,T,D) -> (B, T//patch, D)
        b, t, d = x.shape
        pad = (-t) % self.patch
        if pad:
            x = torch.cat([x, x.new_zeros(b, pad, d)], 1)
            if mask is not None:
                mask = torch.cat([mask, mask.new_ones(b, pad)], 1)
        tok = self.proj(x.transpose(1, 2)).transpose(1, 2)
        if mask is not None:
            # a patch is padding only if every frame inside it was padding
            mask = mask.view(b, -1, self.patch).all(-1)
        return tok, mask


class TemporalTransformer(nn.Module):
    """Pre-norm transformer encoder stack over a token sequence."""

    def __init__(self, d_model, n_heads, n_layers, ff_mult=4, dropout=0.1):
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads,
            dim_feedforward=d_model * ff_mult, dropout=dropout,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.enc = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x, key_padding_mask=None):
        if key_padding_mask is not None:
            # guard: an all-padding row makes softmax produce NaN
            all_pad = key_padding_mask.all(dim=1)
            if all_pad.any():
                key_padding_mask = key_padding_mask.clone()
                key_padding_mask[all_pad, 0] = False
        return self.norm(self.enc(x, src_key_padding_mask=key_padding_mask))


class VisualEncoder(nn.Module):
    """InputAdapter -> patch tokenisation -> temporal transformer.

    Replaces MDDformer's 4-block dilated TCN, which is trained from scratch and
    has no mechanism for long-range temporal context.
    """

    def __init__(self, in_dim, d_model=192, n_heads=6, n_layers=3,
                 patch=15, dropout=0.1):
        super().__init__()
        self.adapter = InputAdapter(in_dim, d_model, dropout)
        self.tokenizer = PatchTokenizer(d_model, patch)
        self.pos = PositionalEncoding(d_model)
        self.drop = nn.Dropout(dropout)
        self.transformer = TemporalTransformer(d_model, n_heads, n_layers,
                                               dropout=dropout)

    def forward(self, x, pad_mask=None):
        x = self.adapter(x)
        x, pad_mask = self.tokenizer(x, pad_mask)
        x = self.drop(self.pos(x))
        return self.transformer(x, pad_mask), pad_mask


class AudioEncoder(nn.Module):
    """Trainable transformer over the precomputed VGGish sequence.

    LMVD ships no waveform, so a speech backbone (WavLM + LoRA) cannot run here;
    the audio input is frozen 128-d VGGish vectors. MDDformer only applies linear
    Q/K/V projections to them -- there is no audio *encoder* at all. Giving the
    branch real depth is the closest available substitute for fine-tuning.
    """

    def __init__(self, in_dim=128, d_model=192, n_heads=6, n_layers=3,
                 patch=3, dropout=0.1):
        super().__init__()
        self.adapter = InputAdapter(in_dim, d_model, dropout)
        self.tokenizer = PatchTokenizer(d_model, patch) if patch > 1 else None
        self.pos = PositionalEncoding(d_model)
        self.drop = nn.Dropout(dropout)
        self.transformer = TemporalTransformer(d_model, n_heads, n_layers,
                                               dropout=dropout)

    def forward(self, x, pad_mask=None):
        x = self.adapter(x)
        if self.tokenizer is not None:
            x, pad_mask = self.tokenizer(x, pad_mask)
        x = self.drop(self.pos(x))
        return self.transformer(x, pad_mask), pad_mask
