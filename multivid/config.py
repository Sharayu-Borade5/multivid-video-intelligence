"""Config loading with OmegaConf + CLI override support."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from omegaconf import DictConfig, OmegaConf


def load_config(path: str, overrides: list[str] | None = None) -> dict:
    """Load YAML config, merge CLI overrides, return plain dict."""
    cfg: DictConfig = OmegaConf.load(path)
    if overrides:
        override_cfg = OmegaConf.from_dotlist(overrides)
        cfg = OmegaConf.merge(cfg, override_cfg)
    return OmegaConf.to_container(cfg, resolve=True)


def save_config(cfg: dict, path: str):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(OmegaConf.create(cfg), path)
