"""
Multi-task loss composition for MultiVID.

Combines:
  - Contrastive loss (visual-audio alignment)
  - Detection loss (bipartite matching on box predictions)
  - Action classification loss (cross-entropy with label smoothing)
  - Optional: audio event classification
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class InfoNCELoss(nn.Module):
    """Visual-audio contrastive alignment (CLIP-style)."""

    def __init__(self, temperature: float = 0.07):
        super().__init__()
        self.logit_scale = nn.Parameter(torch.ones([]) * (1 / temperature).log())

    def forward(self, visual: torch.Tensor, audio: torch.Tensor) -> torch.Tensor:
        visual = F.normalize(visual, dim=-1)
        audio  = F.normalize(audio, dim=-1)
        scale  = self.logit_scale.exp().clamp(max=100)
        logits = scale * visual @ audio.T  # (B, B)
        labels = torch.arange(len(visual), device=visual.device)
        loss = (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2
        return loss


class LabelSmoothCrossEntropy(nn.Module):
    def __init__(self, smoothing: float = 0.1):
        super().__init__()
        self.smoothing = smoothing

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        n_classes = logits.size(-1)
        with torch.no_grad():
            soft = torch.full_like(logits, self.smoothing / (n_classes - 1))
            soft.scatter_(-1, targets.unsqueeze(-1), 1.0 - self.smoothing)
        return -(soft * F.log_softmax(logits, dim=-1)).sum(dim=-1).mean()


class MultiTaskLoss(nn.Module):
    """Weighted sum of all task losses."""

    def __init__(self, cfg: dict):
        super().__init__()
        self.contrastive = InfoNCELoss(temperature=cfg.get("contrastive", {}).get("temperature", 0.07))
        self.action_loss = LabelSmoothCrossEntropy(
            smoothing=cfg.get("action", {}).get("label_smoothing", 0.1)
        )
        self.weights = {
            "contrastive": cfg.get("contrastive", {}).get("weight", 1.0),
            "detection":   cfg.get("detection",   {}).get("weight", 2.0),
            "action":      cfg.get("action",       {}).get("weight", 1.5),
        }

    def forward(self, outputs: dict, batch: dict) -> dict[str, torch.Tensor]:
        losses: dict[str, torch.Tensor] = {}

        # Contrastive visual-audio alignment
        if "visual_pooled" in outputs and "audio_pooled" in outputs:
            losses["contrastive"] = self.contrastive(
                outputs["visual_pooled"], outputs["audio_pooled"]
            )

        # Action classification
        if "action_logits" in outputs and "action_label" in batch:
            losses["action"] = self.action_loss(
                outputs["action_logits"], batch["action_label"]
            )

        # Weighted total
        total = sum(self.weights.get(k, 1.0) * v for k, v in losses.items())
        losses["total"] = total
        return losses
