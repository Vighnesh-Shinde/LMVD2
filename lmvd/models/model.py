"""GatedAVFormer: the joint audio-visual depression model.

One model, one loss. Both encoders and the fusion module receive gradient in the
same backward pass -- this is not two independently trained branches stitched
together at inference.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import torch
import torch.nn as nn

from .encoders import AudioEncoder, VisualEncoder
from .fusion import HybridGatedCrossAttention, masked_mean


@dataclass
class ModelConfig:
    visual_dim: int = 185
    audio_dim: int = 128
    d_model: int = 192
    n_heads: int = 6
    v_layers: int = 3
    a_layers: int = 3
    fusion_heads: int = 6
    visual_patch: int = 15       # 915 steps -> 61 tokens
    audio_patch: int = 3         # 186 steps -> 62 tokens
    dropout: float = 0.3         # high: ~1.8k samples
    head_hidden: int = 256
    n_classes: int = 2
    modality_dropout: float = 0.15  # randomly blank a whole modality while training
    aux_heads: bool = True       # per-branch unimodal supervision
    # Frame-difference features. Measured WORSE in a full 10-fold comparison
    # (75.61 vs 76.58 acc, participant protocol), so off by default. Kept
    # because the motivation is sound and it may help with a longer schedule.
    use_deltas: bool = False


class GatedAVFormer(nn.Module):
    def __init__(self, cfg: ModelConfig | None = None):
        super().__init__()
        self.cfg = cfg or ModelConfig()
        c = self.cfg

        v_in = c.visual_dim * 2 if c.use_deltas else c.visual_dim
        a_in = c.audio_dim * 2 if c.use_deltas else c.audio_dim
        self.visual = VisualEncoder(v_in, c.d_model, c.n_heads,
                                    c.v_layers, c.visual_patch, c.dropout)
        self.audio = AudioEncoder(a_in, c.d_model, c.n_heads,
                                  c.a_layers, c.audio_patch, c.dropout)
        self.fusion = HybridGatedCrossAttention(c.d_model, c.fusion_heads, c.dropout)

        # Classifier head: two FC layers + softmax (softmax applied in the loss).
        self.head = nn.Sequential(
            nn.LayerNorm(c.d_model * 2),
            nn.Dropout(c.dropout),
            nn.Linear(c.d_model * 2, c.head_hidden),
            nn.GELU(),
            nn.Dropout(c.dropout),
            nn.Linear(c.head_hidden, c.n_classes),
        )

        # Auxiliary unimodal heads. Without them the fusion gate has no reason to
        # differentiate: in run 1 both gates sat pinned at ~0.5 for every sample.
        # Forcing each branch to be independently predictive gives the gate a real
        # quality signal to arbitrate between.
        if c.aux_heads:
            self.aux_v = nn.Linear(c.d_model, c.n_classes)
            self.aux_a = nn.Linear(c.d_model, c.n_classes)

    def forward(self, visual, audio, v_len=None, a_len=None):
        v_mask = _pad_mask(visual, v_len)
        a_mask = _pad_mask(audio, a_len)

        if self.training and self.cfg.modality_dropout > 0:
            visual, audio = self._modality_dropout(visual, audio)

        if self.cfg.use_deltas:
            visual = torch.cat([visual, _delta(visual)], dim=-1)
            audio = torch.cat([audio, _delta(audio)], dim=-1)

        v, v_mask = self.visual(visual, v_mask)
        a, a_mask = self.audio(audio, a_mask)
        fused, g_a, g_v = self.fusion(a, v, a_mask, v_mask)

        aux = {"gate_audio": g_a, "gate_visual": g_v}
        if self.cfg.aux_heads:
            aux["logits_visual"] = self.aux_v(masked_mean(v, v_mask))
            aux["logits_audio"] = self.aux_a(masked_mean(a, a_mask))
        return self.head(fused), aux

    def _modality_dropout(self, visual, audio):
        """Blank one modality for a random subset of the batch.

        Forces the gate to learn what a missing/uninformative modality looks like
        instead of always seeing both present, and stops the model collapsing onto
        whichever branch converges first. Never blanks both for the same sample.
        """
        b = visual.size(0)
        p = self.cfg.modality_dropout
        drop_v = torch.rand(b, device=visual.device) < p
        drop_a = (torch.rand(b, device=audio.device) < p) & ~drop_v
        visual = visual.masked_fill(drop_v[:, None, None], 0.0)
        audio = audio.masked_fill(drop_a[:, None, None], 0.0)
        return visual, audio

    def param_summary(self) -> dict:
        def n(m):
            return sum(p.numel() for p in m.parameters() if p.requires_grad)
        return {
            "visual_encoder": n(self.visual),
            "audio_encoder": n(self.audio),
            "fusion": n(self.fusion),
            "head": n(self.head),
            "total": n(self),
            "config": asdict(self.cfg),
        }


def _delta(x):
    """Frame-to-frame difference, zero-padded at t=0. (B,T,D) -> (B,T,D).

    Psychomotor retardation is a *motion* symptom -- slowed movement, reduced
    expressive change. Absolute frame values only encode posture; the derivative
    encodes rate of change. Computed on GPU so it costs no extra data loading.
    """
    d = x[:, 1:] - x[:, :-1]
    return torch.cat([torch.zeros_like(x[:, :1]), d], dim=1)


def _pad_mask(x, lengths):
    """(B,T) bool mask, True where the step is padding."""
    if lengths is None:
        return None
    t = x.size(1)
    ar = torch.arange(t, device=x.device)[None, :]
    return ar >= lengths.to(x.device)[:, None]
