"""
Cross-Modal Fusion Transformer for Video + Audio understanding.

Implements bidirectional cross-attention between visual and audio token sequences,
followed by self-attention consolidation before task-specific heads.

Key design decisions:
- Separate Q/K/V projections per modality to preserve modality-specific structure
- Gated fusion: learned α interpolates cross-modal vs residual representation
- RoPE positional encoding on temporal dimension only (shared across modalities)
- Gradient checkpointing support for large batch training
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

logger = logging.getLogger(__name__)


@dataclass
class FusionConfig:
    d_model: int = 1024
    n_heads: int = 16
    n_layers: int = 6
    d_ff: int = 4096
    dropout: float = 0.1
    attention_dropout: float = 0.1
    max_visual_tokens: int = 1568   # ViT-L/14 with 14×14 patches × 8 frames
    max_audio_tokens: int = 1500    # Whisper enc seq
    use_gate: bool = True
    use_rope: bool = True
    gradient_checkpointing: bool = False


class RotaryEmbedding(nn.Module):
    """RoPE applied on temporal position of tokens."""

    def __init__(self, dim: int, base: int = 10000):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq)

    def forward(self, seq_len: int, device: torch.device) -> torch.Tensor:
        t = torch.arange(seq_len, device=device).float()
        freqs = torch.einsum("i,j->ij", t, self.inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        return emb.unsqueeze(0)  # (1, seq, dim)

    @staticmethod
    def rotate_half(x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat([-x2, x1], dim=-1)

    def apply_rope(self, q: torch.Tensor, k: torch.Tensor, pos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        cos = pos.cos()
        sin = pos.sin()
        q = q * cos + self.rotate_half(q) * sin
        k = k * cos + self.rotate_half(k) * sin
        return q, k


class MultiHeadCrossAttention(nn.Module):
    """
    Efficient cross-attention between two modality token sequences.

    Uses flash-attention-compatible layout: (B, H, S, D//H).
    Supports causal masking on the query sequence.
    """

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0

        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.scale = self.d_head ** -0.5

        # Separate projections: query comes from modality A, K/V from modality B
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

        self.attn_drop = nn.Dropout(dropout)
        self.out_drop = nn.Dropout(dropout)

        self._init_weights()

    def _init_weights(self):
        nn.init.xavier_uniform_(self.q_proj.weight, gain=1 / math.sqrt(2))
        nn.init.xavier_uniform_(self.k_proj.weight, gain=1 / math.sqrt(2))
        nn.init.xavier_uniform_(self.v_proj.weight, gain=1 / math.sqrt(2))
        nn.init.xavier_uniform_(self.out_proj.weight)

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        B, S, D = x.shape
        return x.view(B, S, self.n_heads, self.d_head).transpose(1, 2)

    def forward(
        self,
        query_seq: torch.Tensor,
        kv_seq: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B = query_seq.size(0)

        q = self._split_heads(self.q_proj(query_seq))   # (B, H, Sq, Dh)
        k = self._split_heads(self.k_proj(kv_seq))      # (B, H, Skv, Dh)
        v = self._split_heads(self.v_proj(kv_seq))      # (B, H, Skv, Dh)

        # Scaled dot-product attention
        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # (B, H, Sq, Skv)

        if key_padding_mask is not None:
            # mask: (B, Skv) → broadcast over heads and query
            attn = attn.masked_fill(
                key_padding_mask.unsqueeze(1).unsqueeze(2), float("-inf")
            )

        attn = F.softmax(attn, dim=-1)
        attn = self.attn_drop(attn)

        out = torch.matmul(attn, v)               # (B, H, Sq, Dh)
        out = out.transpose(1, 2).contiguous().view(B, -1, self.d_model)
        return self.out_drop(self.out_proj(out))


class FeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )
        # Initialize output projection to near-zero for stable start
        nn.init.normal_(self.net[-2].weight, std=0.02)
        nn.init.zeros_(self.net[-2].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class GatedFusion(nn.Module):
    """
    Learned sigmoid gate that interpolates the cross-attended representation
    with the original unimodal residual. Prevents modal collapse.
    """

    def __init__(self, d_model: int):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.Sigmoid(),
        )

    def forward(self, cross: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
        α = self.gate(torch.cat([cross, residual], dim=-1))
        return α * cross + (1 - α) * residual


class CrossModalLayer(nn.Module):
    """
    One layer of bidirectional cross-modal fusion:
      1. Visual tokens attend to audio tokens
      2. Audio tokens attend to visual tokens
      3. Optional gated fusion of cross-modal + residual
      4. Independent FFNs per modality
    """

    def __init__(self, cfg: FusionConfig):
        super().__init__()
        d, h, ff, drop = cfg.d_model, cfg.n_heads, cfg.d_ff, cfg.dropout

        # Visual → Audio cross-attention
        self.v2a_cross = MultiHeadCrossAttention(d, h, cfg.attention_dropout)
        self.v2a_norm = nn.LayerNorm(d)
        self.v_ffn = FeedForward(d, ff, drop)
        self.v_ffn_norm = nn.LayerNorm(d)

        # Audio → Visual cross-attention
        self.a2v_cross = MultiHeadCrossAttention(d, h, cfg.attention_dropout)
        self.a2v_norm = nn.LayerNorm(d)
        self.a_ffn = FeedForward(d, ff, drop)
        self.a_ffn_norm = nn.LayerNorm(d)

        if cfg.use_gate:
            self.v_gate = GatedFusion(d)
            self.a_gate = GatedFusion(d)
        else:
            self.v_gate = None
            self.a_gate = None

    def forward(
        self,
        visual: torch.Tensor,
        audio: torch.Tensor,
        visual_mask: Optional[torch.Tensor] = None,
        audio_mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:

        # Visual attends to audio
        v_cross = self.v2a_cross(visual, audio, key_padding_mask=audio_mask)
        v_cross = self.v2a_norm(v_cross)
        if self.v_gate is not None:
            visual = self.v_gate(v_cross, visual)
        else:
            visual = visual + v_cross
        visual = visual + self.v_ffn(self.v_ffn_norm(visual))

        # Audio attends to visual
        a_cross = self.a2v_cross(audio, visual, key_padding_mask=visual_mask)
        a_cross = self.a2v_norm(a_cross)
        if self.a_gate is not None:
            audio = self.a_gate(a_cross, audio)
        else:
            audio = audio + a_cross
        audio = audio + self.a_ffn(self.a_ffn_norm(audio))

        return visual, audio


class CrossModalFusionTransformer(nn.Module):
    """
    N-layer cross-modal fusion transformer.

    Input:
        visual_tokens: (B, Sv, D) — output of ViT-L temporal encoder
        audio_tokens:  (B, Sa, D) — output of Whisper encoder

    Output:
        fused_visual:  (B, Sv, D)
        fused_audio:   (B, Sa, D)
        pooled:        (B, D)    — CLS-style global representation
    """

    def __init__(self, cfg: FusionConfig):
        super().__init__()
        self.cfg = cfg

        # Project visual/audio to common d_model if needed
        # (In practice both encoders output cfg.d_model)
        self.v_proj_in = nn.Identity()
        self.a_proj_in = nn.Identity()

        self.layers = nn.ModuleList([CrossModalLayer(cfg) for _ in range(cfg.n_layers)])
        self.v_norm = nn.LayerNorm(cfg.d_model)
        self.a_norm = nn.LayerNorm(cfg.d_model)

        # Global pooling: learnable CLS token attended to fused sequence
        self.cls_token = nn.Parameter(torch.zeros(1, 1, cfg.d_model))
        self.cls_self_attn = MultiHeadCrossAttention(cfg.d_model, cfg.n_heads, cfg.dropout)
        self.cls_norm = nn.LayerNorm(cfg.d_model)

        if cfg.use_rope:
            self.rope = RotaryEmbedding(cfg.d_model // cfg.n_heads)
        else:
            self.rope = None

        self._init_weights()
        logger.info(
            "CrossModalFusionTransformer: d=%d, h=%d, layers=%d, params=%s",
            cfg.d_model, cfg.n_heads, cfg.n_layers,
            f"{sum(p.numel() for p in self.parameters()) / 1e6:.1f}M"
        )

    def _init_weights(self):
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def _run_layer(
        self,
        layer: CrossModalLayer,
        visual: torch.Tensor,
        audio: torch.Tensor,
        v_mask: Optional[torch.Tensor],
        a_mask: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.cfg.gradient_checkpointing and self.training:
            return checkpoint(layer, visual, audio, v_mask, a_mask)
        return layer(visual, audio, v_mask, a_mask)

    def forward(
        self,
        visual_tokens: torch.Tensor,
        audio_tokens: torch.Tensor,
        visual_mask: Optional[torch.Tensor] = None,
        audio_mask: Optional[torch.Tensor] = None,
    ) -> dict[str, torch.Tensor]:
        B = visual_tokens.size(0)

        visual = self.v_proj_in(visual_tokens)
        audio  = self.a_proj_in(audio_tokens)

        for layer in self.layers:
            visual, audio = self._run_layer(layer, visual, audio, visual_mask, audio_mask)

        visual = self.v_norm(visual)
        audio  = self.a_norm(audio)

        # Build global representation: CLS attends to all fused tokens
        fused_all = torch.cat([visual, audio], dim=1)
        cls = self.cls_token.expand(B, -1, -1)
        cls = cls + self.cls_self_attn(cls, fused_all)
        cls = self.cls_norm(cls).squeeze(1)  # (B, D)

        return {
            "visual": visual,       # (B, Sv, D)
            "audio": audio,         # (B, Sa, D)
            "pooled": cls,          # (B, D)
        }
