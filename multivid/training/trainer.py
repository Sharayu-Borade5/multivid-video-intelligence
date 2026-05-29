"""
Distributed multi-task trainer for MultiVID.

Supports:
- PyTorch DDP (single/multi-node)
- Automatic Mixed Precision (GradScaler + autocast)
- Gradient accumulation and clipping
- Task-weighted multi-loss training
- MLflow + TensorBoard experiment tracking
- Checkpoint resumption with exact optimizer state
- EMA model averaging for stable evaluation
"""

from __future__ import annotations

import json
import logging
import os
import time
from collections import defaultdict
from copy import deepcopy
from pathlib import Path
from typing import Any, Optional

import mlflow
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim import AdamW
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from multivid.training.losses import MultiTaskLoss
from multivid.training.optimizers import build_optimizer, build_scheduler

logger = logging.getLogger(__name__)


class EMA:
    """Exponential moving average of model parameters for stable evaluation."""

    def __init__(self, model: nn.Module, decay: float = 0.9999):
        self.decay = decay
        self.shadow: dict[str, torch.Tensor] = {}
        self._backup: dict[str, torch.Tensor] = {}
        self.register(model)

    def register(self, model: nn.Module):
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()

    @torch.no_grad()
    def update(self, model: nn.Module):
        for name, param in model.named_parameters():
            if param.requires_grad and name in self.shadow:
                self.shadow[name] = (
                    self.decay * self.shadow[name] + (1.0 - self.decay) * param.data
                )

    def apply_shadow(self, model: nn.Module):
        for name, param in model.named_parameters():
            if param.requires_grad and name in self.shadow:
                self._backup[name] = param.data.clone()
                param.data.copy_(self.shadow[name])

    def restore(self, model: nn.Module):
        for name, param in model.named_parameters():
            if param.requires_grad and name in self._backup:
                param.data.copy_(self._backup[name])
        self._backup.clear()


class AverageMeter:
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = self.avg = self.sum = self.count = 0.0

    def update(self, val: float, n: int = 1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


class MultiVIDTrainer:
    """
    End-to-end trainer for the MultiVID fusion system.

    Lifecycle:
        trainer = MultiVIDTrainer(model, cfg, rank, world_size)
        trainer.train(train_loader, val_loader)
    """

    def __init__(
        self,
        model: nn.Module,
        cfg: dict,
        rank: int = 0,
        world_size: int = 1,
        output_dir: str = "checkpoints",
    ):
        self.cfg = cfg
        self.rank = rank
        self.world_size = world_size
        self.is_main = rank == 0
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.device = torch.device(f"cuda:{rank}" if torch.cuda.is_available() else "cpu")

        # Wrap model in DDP
        model = model.to(self.device)
        if world_size > 1:
            self.model = DDP(model, device_ids=[rank], find_unused_parameters=False)
        else:
            self.model = model

        self.raw_model = self.model.module if world_size > 1 else self.model

        # AMP
        self.use_amp = cfg["training"].get("amp", True) and self.device.type == "cuda"
        self.scaler = GradScaler(enabled=self.use_amp)

        # EMA
        self.ema: Optional[EMA] = None
        if cfg["training"].get("ema", True):
            self.ema = EMA(self.raw_model, decay=cfg["training"].get("ema_decay", 0.9999))

        # Loss
        self.criterion = MultiTaskLoss(cfg["loss"])

        # Optimizer + scheduler (built after model is on device)
        self.optimizer = build_optimizer(self.raw_model, cfg["optimizer"])
        self.scheduler = None  # built in train() after knowing total steps

        # Tracking
        self.global_step = 0
        self.current_epoch = 0
        self.best_metric = 0.0
        self.no_improve_epochs = 0

        if self.is_main:
            self.writer = SummaryWriter(str(self.output_dir / "tb_logs"))
            mlflow.set_experiment(cfg.get("experiment_name", "multivid"))
            mlflow.start_run(run_name=cfg.get("run_name", "default"))
            mlflow.log_params(self._flatten(cfg))
        else:
            self.writer = None

        logger.info(
            "[rank %d] Trainer ready — device=%s, amp=%s, ema=%s",
            rank, self.device, self.use_amp, self.ema is not None,
        )

    # ──────────────────────────────── training loop ──────────────────────────────

    def train(self, train_loader: DataLoader, val_loader: DataLoader):
        cfg_t = self.cfg["training"]
        n_epochs        = cfg_t["epochs"]
        accum_steps     = cfg_t.get("gradient_accumulation", 1)
        patience        = cfg_t.get("patience", 10)
        eval_every      = cfg_t.get("eval_every_epochs", 1)
        save_every      = cfg_t.get("save_every_epochs", 5)

        total_steps = len(train_loader) * n_epochs // accum_steps
        self.scheduler = build_scheduler(self.optimizer, cfg_t, total_steps)

        for epoch in range(self.current_epoch, n_epochs):
            self.current_epoch = epoch

            if self.world_size > 1:
                train_loader.sampler.set_epoch(epoch)

            train_metrics = self._train_epoch(train_loader, accum_steps)

            if epoch % eval_every == 0:
                val_metrics = self._eval_epoch(val_loader)
                self._log_metrics("val", val_metrics, epoch)

                primary = val_metrics.get("mAP_action", val_metrics.get("loss", 0.0))
                improved = primary > self.best_metric
                if improved:
                    self.best_metric = primary
                    self.no_improve_epochs = 0
                    self._save_checkpoint("best.pt")
                else:
                    self.no_improve_epochs += 1

            self._log_metrics("train", train_metrics, epoch)

            if epoch % save_every == 0:
                self._save_checkpoint(f"epoch_{epoch:04d}.pt")

            if patience > 0 and self.no_improve_epochs >= patience:
                logger.info("Early stopping at epoch %d (no improvement for %d epochs)", epoch, patience)
                break

        if self.is_main:
            self.writer.close()
            mlflow.end_run()

        logger.info("Training complete. Best metric: %.4f", self.best_metric)

    def _train_epoch(self, loader: DataLoader, accum_steps: int) -> dict[str, float]:
        self.model.train()
        meters: dict[str, AverageMeter] = defaultdict(AverageMeter)
        t0 = time.perf_counter()

        self.optimizer.zero_grad(set_to_none=True)

        for step, batch in enumerate(loader):
            batch = {k: v.to(self.device, non_blocking=True) if isinstance(v, torch.Tensor) else v
                     for k, v in batch.items()}

            with autocast(enabled=self.use_amp):
                outputs = self.model(
                    visual_frames=batch["frames"],
                    audio_mel=batch.get("audio_mel"),
                    temporal_mask=batch.get("temporal_mask"),
                )
                loss_dict = self.criterion(outputs, batch)
                loss = loss_dict["total"] / accum_steps

            self.scaler.scale(loss).backward()

            if (step + 1) % accum_steps == 0:
                self.scaler.unscale_(self.optimizer)
                grad_norm = nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.cfg["training"].get("grad_clip", 1.0)
                )
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad(set_to_none=True)

                if self.scheduler is not None:
                    self.scheduler.step()

                if self.ema is not None:
                    self.ema.update(self.raw_model)

                self.global_step += 1

                for k, v in loss_dict.items():
                    meters[k].update(float(v))
                meters["grad_norm"].update(float(grad_norm))

                if self.is_main and self.global_step % 50 == 0:
                    self._log_step(meters, grad_norm)

        elapsed = time.perf_counter() - t0
        throughput = len(loader.dataset) / elapsed
        logger.info("[Epoch %d] train time=%.1fs, throughput=%.1f samples/s",
                    self.current_epoch, elapsed, throughput)

        return {k: m.avg for k, m in meters.items()}

    @torch.no_grad()
    def _eval_epoch(self, loader: DataLoader) -> dict[str, float]:
        self.model.eval()
        if self.ema is not None:
            self.ema.apply_shadow(self.raw_model)

        meters: dict[str, AverageMeter] = defaultdict(AverageMeter)
        all_preds, all_labels = [], []

        for batch in loader:
            batch = {k: v.to(self.device, non_blocking=True) if isinstance(v, torch.Tensor) else v
                     for k, v in batch.items()}

            with autocast(enabled=self.use_amp):
                outputs = self.model(
                    visual_frames=batch["frames"],
                    audio_mel=batch.get("audio_mel"),
                    temporal_mask=batch.get("temporal_mask"),
                )
                loss_dict = self.criterion(outputs, batch)

            for k, v in loss_dict.items():
                meters[k].update(float(v))

            if "action_logits" in outputs:
                preds = outputs["action_logits"].argmax(-1).cpu()
                all_preds.extend(preds.tolist())
                all_labels.extend(batch["action_label"].cpu().tolist())

        if self.ema is not None:
            self.ema.restore(self.raw_model)

        metrics = {k: m.avg for k, m in meters.items()}

        if all_preds:
            correct = sum(p == l for p, l in zip(all_preds, all_labels))
            metrics["top1_acc"] = correct / len(all_labels)

        if self.world_size > 1:
            metrics = self._reduce_metrics(metrics)

        return metrics

    # ──────────────────────────────── utilities ──────────────────────────────────

    def _log_step(self, meters: dict[str, AverageMeter], grad_norm: float):
        for k, m in meters.items():
            self.writer.add_scalar(f"train_step/{k}", m.val, self.global_step)
        self.writer.add_scalar("train_step/lr", self.optimizer.param_groups[0]["lr"], self.global_step)

    def _log_metrics(self, split: str, metrics: dict[str, float], epoch: int):
        if not self.is_main:
            return
        for k, v in metrics.items():
            if not isinstance(v, float):
                continue
            self.writer.add_scalar(f"{split}/{k}", v, epoch)
            mlflow.log_metric(f"{split}_{k}", v, step=epoch)
        logger.info("[Epoch %d] %s: %s", epoch, split,
                    " | ".join(f"{k}={v:.4f}" for k, v in metrics.items() if isinstance(v, float)))

    def _save_checkpoint(self, filename: str):
        if not self.is_main:
            return
        path = self.output_dir / filename
        state = {
            "epoch":         self.current_epoch,
            "global_step":   self.global_step,
            "best_metric":   self.best_metric,
            "model":         self.raw_model.state_dict(),
            "optimizer":     self.optimizer.state_dict(),
            "scaler":        self.scaler.state_dict(),
            "scheduler":     self.scheduler.state_dict() if self.scheduler else None,
            "ema_shadow":    self.ema.shadow if self.ema else None,
            "config":        self.cfg,
        }
        torch.save(state, path)
        logger.info("Saved checkpoint: %s", path)

    def load_checkpoint(self, path: str):
        state = torch.load(path, map_location=self.device)
        self.raw_model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.scaler.load_state_dict(state["scaler"])
        if state.get("scheduler") and self.scheduler:
            self.scheduler.load_state_dict(state["scheduler"])
        if state.get("ema_shadow") and self.ema:
            self.ema.shadow = {k: v.to(self.device) for k, v in state["ema_shadow"].items()}
        self.current_epoch = state["epoch"] + 1
        self.global_step   = state["global_step"]
        self.best_metric   = state["best_metric"]
        logger.info("Resumed from %s (epoch=%d, best=%.4f)", path, state["epoch"], state["best_metric"])

    def _reduce_metrics(self, metrics: dict[str, float]) -> dict[str, float]:
        """All-reduce scalar metrics across DDP workers."""
        keys = sorted(metrics.keys())
        vals = torch.tensor([metrics[k] for k in keys], device=self.device)
        dist.all_reduce(vals, op=dist.ReduceOp.AVG)
        return {k: float(vals[i]) for i, k in enumerate(keys)}

    @staticmethod
    def _flatten(d: dict, prefix: str = "") -> dict[str, Any]:
        out = {}
        for k, v in d.items():
            key = f"{prefix}.{k}" if prefix else k
            if isinstance(v, dict):
                out.update(MultiVIDTrainer._flatten(v, key))
            else:
                out[key] = v
        return out
