"""
Optimizer and LR scheduler factory with differential learning rates.

Differential LR: backbone parameters get 10× lower LR than task heads.
This prevents overwriting rich pretrained representations during fine-tuning.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR


def build_optimizer(model: nn.Module, cfg: dict) -> AdamW:
    """
    Build AdamW with per-group learning rates.

    Groups:
      backbone_params: visual/audio encoder weights (lower LR)
      head_params:     fusion, detection, action heads (base LR)
    """
    diff_lr = cfg.get("differential_lr", {})
    backbone_lr = diff_lr.get("backbone", cfg["lr"] * 0.1)
    head_lr     = diff_lr.get("heads",    cfg["lr"])
    fusion_lr   = diff_lr.get("fusion",   cfg["lr"])

    backbone_names = {"visual_encoder", "audio_encoder"}
    fusion_names   = {"fusion"}

    backbone_params, fusion_params, head_params = [], [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        group = name.split(".")[0]
        if group in backbone_names:
            backbone_params.append(param)
        elif group in fusion_names:
            fusion_params.append(param)
        else:
            head_params.append(param)

    param_groups = [
        {"params": backbone_params, "lr": backbone_lr, "name": "backbone"},
        {"params": fusion_params,   "lr": fusion_lr,   "name": "fusion"},
        {"params": head_params,     "lr": head_lr,      "name": "heads"},
    ]
    # Remove empty groups
    param_groups = [g for g in param_groups if g["params"]]

    return AdamW(
        param_groups,
        weight_decay=cfg.get("weight_decay", 0.05),
        betas=tuple(cfg.get("betas", [0.9, 0.999])),
        eps=cfg.get("eps", 1e-8),
    )


def build_scheduler(optimizer: AdamW, cfg: dict, total_steps: int):
    """Cosine with linear warmup."""
    warmup_steps  = int(total_steps * cfg.get("warmup_epochs", 5) / cfg.get("epochs", 100))
    warmup = LinearLR(optimizer, start_factor=1e-3, total_iters=warmup_steps)
    cosine = CosineAnnealingLR(
        optimizer,
        T_max=total_steps - warmup_steps,
        eta_min=cfg.get("min_lr", 1e-6),
    )
    return SequentialLR(optimizer, schedulers=[warmup, cosine], milestones=[warmup_steps])
