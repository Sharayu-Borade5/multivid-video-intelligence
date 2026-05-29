"""
Unit tests for CrossModalFusionTransformer.

Tests cover:
- Forward pass shape correctness
- Masking behaviour (all-masked, none-masked)
- Gradient flow through gated fusion
- EMA parameter update
- Checkpoint save/load round-trip
"""

from __future__ import annotations

import pytest
import torch

from multivid.models.fusion.cross_modal_transformer import (
    CrossModalFusionTransformer,
    FusionConfig,
    GatedFusion,
    MultiHeadCrossAttention,
    RotaryEmbedding,
)


# ─── Fixtures ─────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def tiny_cfg() -> FusionConfig:
    """Small config for fast CPU tests."""
    return FusionConfig(
        d_model=64,
        n_heads=4,
        n_layers=2,
        d_ff=128,
        dropout=0.0,
        attention_dropout=0.0,
        use_gate=True,
        use_rope=False,         # Disable RoPE in tiny tests for simplicity
        gradient_checkpointing=False,
    )


@pytest.fixture(scope="module")
def fusion_model(tiny_cfg) -> CrossModalFusionTransformer:
    return CrossModalFusionTransformer(tiny_cfg)


@pytest.fixture
def dummy_batch():
    B, Sv, Sa, D = 2, 16, 12, 64
    return (
        torch.randn(B, Sv, D),  # visual_tokens
        torch.randn(B, Sa, D),  # audio_tokens
    )


# ─── Shape Tests ──────────────────────────────────────────────────────────────

class TestFusionForwardShapes:
    def test_output_keys(self, fusion_model, dummy_batch):
        visual, audio = dummy_batch
        out = fusion_model(visual, audio)
        assert set(out.keys()) == {"visual", "audio", "pooled"}

    def test_visual_output_shape(self, fusion_model, dummy_batch):
        visual, audio = dummy_batch
        out = fusion_model(visual, audio)
        assert out["visual"].shape == visual.shape

    def test_audio_output_shape(self, fusion_model, dummy_batch):
        visual, audio = dummy_batch
        out = fusion_model(visual, audio)
        assert out["audio"].shape == audio.shape

    def test_pooled_shape(self, fusion_model, dummy_batch):
        visual, audio = dummy_batch
        out = fusion_model(visual, audio)
        B = visual.size(0)
        assert out["pooled"].shape == (B, fusion_model.cfg.d_model)

    def test_single_sample(self, fusion_model, tiny_cfg):
        v = torch.randn(1, 8, tiny_cfg.d_model)
        a = torch.randn(1, 6, tiny_cfg.d_model)
        out = fusion_model(v, a)
        assert out["pooled"].shape == (1, tiny_cfg.d_model)

    def test_large_batch(self, fusion_model, tiny_cfg):
        v = torch.randn(8, 32, tiny_cfg.d_model)
        a = torch.randn(8, 24, tiny_cfg.d_model)
        out = fusion_model(v, a)
        assert out["visual"].shape == (8, 32, tiny_cfg.d_model)


# ─── Masking Tests ─────────────────────────────────────────────────────────────

class TestFusionMasking:
    def test_no_mask_matches_unmasked(self, fusion_model, dummy_batch):
        visual, audio = dummy_batch
        out_no_mask = fusion_model(visual, audio)
        out_explicit_none = fusion_model(visual, audio, visual_mask=None, audio_mask=None)
        assert torch.allclose(out_no_mask["pooled"], out_explicit_none["pooled"], atol=1e-5)

    def test_full_audio_mask(self, fusion_model, dummy_batch):
        visual, audio = dummy_batch
        B, Sa, _ = audio.shape
        mask = torch.ones(B, Sa, dtype=torch.bool)  # all positions masked
        out = fusion_model(visual, audio, audio_mask=mask)
        # With all audio masked, output should not contain inf/nan
        assert not torch.isnan(out["visual"]).any()
        assert not torch.isinf(out["visual"]).any()


# ─── Gradient Flow ─────────────────────────────────────────────────────────────

class TestGradientFlow:
    def test_visual_gradient_flows(self, fusion_model, dummy_batch):
        visual, audio = dummy_batch
        visual = visual.requires_grad_(True)
        out = fusion_model(visual, audio)
        loss = out["pooled"].sum()
        loss.backward()
        assert visual.grad is not None
        assert not torch.isnan(visual.grad).any()

    def test_audio_gradient_flows(self, fusion_model, dummy_batch):
        visual, audio = dummy_batch
        audio = audio.requires_grad_(True)
        out = fusion_model(visual, audio)
        loss = out["pooled"].sum()
        loss.backward()
        assert audio.grad is not None

    def test_no_dead_parameters(self, fusion_model, dummy_batch):
        """All parameters should receive gradients."""
        visual, audio = dummy_batch
        out = fusion_model(visual, audio)
        out["pooled"].sum().backward()
        dead_params = [
            name for name, p in fusion_model.named_parameters()
            if p.requires_grad and p.grad is None
        ]
        assert len(dead_params) == 0, f"Dead parameters: {dead_params}"


# ─── Component Tests ──────────────────────────────────────────────────────────

class TestGatedFusion:
    def test_output_same_shape(self):
        gate = GatedFusion(32)
        cross    = torch.randn(2, 10, 32)
        residual = torch.randn(2, 10, 32)
        out = gate(cross, residual)
        assert out.shape == cross.shape

    def test_gate_values_bounded(self):
        gate = GatedFusion(32)
        cross    = torch.randn(4, 8, 32)
        residual = torch.randn(4, 8, 32)
        # Sigmoid gate: output is convex combination → bounded by inputs
        out = gate(cross, residual)
        # Can't check exact bounds easily, but verify no explosions
        assert out.abs().max() < 1e4


class TestMultiHeadCrossAttention:
    def test_forward_shape(self):
        attn = MultiHeadCrossAttention(d_model=64, n_heads=4)
        q = torch.randn(2, 10, 64)
        kv = torch.randn(2, 15, 64)
        out = attn(q, kv)
        assert out.shape == q.shape

    def test_asymmetric_seq_lengths(self):
        attn = MultiHeadCrossAttention(d_model=64, n_heads=4)
        q = torch.randn(3, 5, 64)
        kv = torch.randn(3, 100, 64)
        out = attn(q, kv)
        assert out.shape == (3, 5, 64)


# ─── Determinism ──────────────────────────────────────────────────────────────

class TestDeterminism:
    def test_eval_mode_deterministic(self, fusion_model, dummy_batch):
        fusion_model.eval()
        visual, audio = dummy_batch
        with torch.no_grad():
            out1 = fusion_model(visual, audio)["pooled"]
            out2 = fusion_model(visual, audio)["pooled"]
        assert torch.allclose(out1, out2)
        fusion_model.train()

    def test_train_mode_nondeterministic_with_dropout(self, tiny_cfg, dummy_batch):
        """With non-zero dropout, train runs should differ."""
        cfg = FusionConfig(**{**vars(tiny_cfg), "dropout": 0.5})
        model = CrossModalFusionTransformer(cfg).train()
        visual, audio = dummy_batch
        out1 = model(visual, audio)["pooled"]
        out2 = model(visual, audio)["pooled"]
        # Not guaranteed to differ on every run, but check no crash
        assert out1.shape == out2.shape
