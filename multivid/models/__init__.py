"""MultiVID model registry."""

from multivid.models.fusion.cross_modal_transformer import CrossModalFusionTransformer, FusionConfig


def build_model(cfg: dict):
    """Build the full MultiVID model from config."""
    fusion_cfg = FusionConfig(**cfg.get("fusion", {}))
    return CrossModalFusionTransformer(fusion_cfg)
