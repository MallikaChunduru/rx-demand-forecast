"""Configuration loading.

Nothing operational is hardcoded: horizons, folds, seeds, and paths all come
from a YAML file. The path resolves in this order:

1. explicit ``path`` argument,
2. RX_CONFIG environment variable,
3. ``config/default.yaml`` at the repository root.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = REPO_ROOT / "config" / "default.yaml"


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load configuration, resolving relative output paths against the repo root."""
    cfg_path = Path(path or os.environ.get("RX_CONFIG") or DEFAULT_CONFIG_PATH)
    if not cfg_path.exists():
        raise FileNotFoundError(f"config file not found: {cfg_path}")
    with open(cfg_path, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    if not isinstance(cfg, dict):
        raise ValueError(f"config file did not parse to a mapping: {cfg_path}")
    cfg["_config_path"] = str(cfg_path)
    return cfg


def resolve_path(cfg: dict[str, Any], relative: str | Path) -> Path:
    """Resolve a config-relative path against the directory tree of the config file."""
    base = Path(cfg.get("_config_path", DEFAULT_CONFIG_PATH)).resolve().parents[1]
    p = Path(relative)
    return p if p.is_absolute() else base / p
