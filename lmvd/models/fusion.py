"""Hybrid Gated Cross-Attention fusion.

MDDformer fuses by computing bidirectional cross-attention maps, concatenating
them, and adding residuals -- but the concatenation is unconditional and
symmetric. Every sample contributes both modalities equally, even when one is
uninformative (a silent clip, a face lost to occlusion for most of the vlog).
"in the wild" vlog data is exactly where that assumption breaks.

This module keeps the bidirectional cross-attention and the residuals, and adds
a learned per-sample gate that scales each modality's contribution before the
concat.
"""
from __future__ import annotations

import torch
import torch.nn as nn


def masked_mean(x, pad_mask=None):
    """Mean over time, ignoring padded steps. x (B,T,D), pad_mask (B,T) True=pad."""
    if pad_mask is None:
        return x.mean(dim=1)
    keep = (~pad_mask).unsqueeze(-1).float()
    return (x * keep).sum(1) / keep.sum(1).clamp(min=1.0)


def masked_std(x, pad_mask=None, eps=1e-5):
    """Std over time, ignoring padded steps.

    Temporal *variability* is itself a depression cue -- psychomotor retardation
    shows up as flattened movement and expression, which a mean-pooled summary
    erases. It also tells the gate how alive a modality is: a dead branch has
    near-zero variance.
    """
    mu = masked_mean(x, pad_mask).unsqueeze(1)
    if pad_mask is None:
        return x.std(dim=1)
    keep = (~pad_mask).unsqueeze(-1).float()
    var = (((x - mu) ** 2) * keep).sum(1) / keep.sum(1).clamp(min=1.0)
    return (var + eps).sqrt()


def pool_mean_std(x, pad_mask=None):
    return torch.cat([masked_mean(x, pad_mask), masked_std(x, pad_mask)], dim=-1)


class CrossAttentionBlock(nn.Module):
    """One direction of cross-attention: `x` attends over `y`, with residuals."""

    def __init__(self, d_model, n_heads, dropout=0.1):
        super().__init__()
        self.norm_q = nn.LayerNorm(d_model)
        self.norm_kv = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout,
                                          batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.norm_ff = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_model * 4), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(d_model * 4, d_model),
        )

    def forward(self, x, y, y_pad_mask=None):
        if y_pad_mask is not None:
            all_pad = y_pad_mask.all(dim=1)
            if all_pad.any():
                y_pad_mask = y_pad_mask.clone()
                y_pad_mask[all_pad, 0] = False
        h, _ = self.attn(self.norm_q(x), self.norm_kv(y), self.norm_kv(y),
                         key_padding_mask=y_pad_mask, need_weights=False)
        x = x + self.drop(h)                 # residual around cross-attention
        return x + self.ff(self.norm_ff(x))  # residual around FFN


class HybridGatedCrossAttention(nn.Module):
    """Bidirectional cross-attention + learned modality gate + concat.

    Returns the fused vector and the two gate values (kept for diagnostics --
    they say which modality the model actually leaned on per sample).
    """

    def __init__(self, d_model, n_heads=6, dropout=0.1, gate_hidden=128):
        super().__init__()
        self.a2v = CrossAttentionBlock(d_model, n_heads, dropout)  # audio <- visual
        self.v2a = CrossAttentionBlock(d_model, n_heads, dropout)  # visual <- audio

        # Residual pathway around the whole fusion, mirroring MDDformer's
        # ablation (Table 5): removing the branch residuals costs ~2.3 F1.
        # Pooling is mean+std, so the residual carries temporal variability too.
        self.res_a = nn.Sequential(nn.LayerNorm(d_model * 2),
                                   nn.Linear(d_model * 2, d_model))
        self.res_v = nn.Sequential(nn.LayerNorm(d_model * 2),
                                   nn.Linear(d_model * 2, d_model))
        self.proj_a = nn.Sequential(nn.LayerNorm(d_model * 2),
                                    nn.Linear(d_model * 2, d_model))
        self.proj_v = nn.Sequential(nn.LayerNorm(d_model * 2),
                                    nn.Linear(d_model * 2, d_model))

        # The gate sees BOTH pooled modalities plus explicit reliability evidence,
        # so it can judge one relative to the other rather than in isolation.
        # Run 1 gated on pooled features alone and the output collapsed to a
        # constant 0.5 (std 0.003 across samples) -- a constant scale is simply
        # absorbed by the classifier, so nothing forced it to vary. The extra
        # scalars (per-modality activity level and valid-length fraction) are
        # signals the gate cannot reproduce from the pooled vectors alone.
        self.gate = nn.Sequential(
            nn.LayerNorm(d_model * 2 + 4),
            nn.Linear(d_model * 2 + 4, gate_hidden), nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(gate_hidden, d_model * 2),
        )
        self.d_model = d_model

    @staticmethod
    def _reliability(x, mask):
        """(B,2): mean activity magnitude and fraction of non-padded steps."""
        act = masked_std(x, mask).mean(-1, keepdim=True)
        frac = ((~mask).float().mean(-1, keepdim=True) if mask is not None
                else torch.ones_like(act))
        return torch.cat([act, frac], dim=-1)

    def forward(self, a, v, a_mask=None, v_mask=None):
        a_f = self.a2v(a, v, v_mask)
        v_f = self.v2a(v, a, a_mask)

        a_vec = (self.proj_a(pool_mean_std(a_f, a_mask))
                 + self.res_a(pool_mean_std(a, a_mask)))
        v_vec = (self.proj_v(pool_mean_std(v_f, v_mask))
                 + self.res_v(pool_mean_std(v, v_mask)))

        rel = torch.cat([self._reliability(a, a_mask),
                         self._reliability(v, v_mask)], dim=-1)
        g = torch.sigmoid(self.gate(torch.cat([a_vec, v_vec, rel], dim=-1)))
        g_a, g_v = g[:, : self.d_model], g[:, self.d_model:]

        fused = torch.cat([g_a * a_vec, g_v * v_vec], dim=-1)
        return fused, g_a.mean(-1), g_v.mean(-1)
