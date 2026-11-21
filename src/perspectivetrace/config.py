"""Configuration loading and canonical config hashing."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG_PATH = Path("config.yaml")


def load_config(path: str | Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Load YAML configuration from disk as a dictionary."""
    cfg_path = Path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config file not found: {cfg_path.resolve()}")
    with cfg_path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping in config file {cfg_path}, got {type(data).__name__}")
    return data


def compute_config_hash(config: dict[str, Any]) -> str:
    """Return a deterministic SHA-256 hex digest of experiment settings.

    Excludes the ``pilot_measured`` telemetry section so recording hardware pilot
    measurements does not invalidate configuration hashes unnecessarily, while
    still hashing model names, thresholds, and runtime settings.
    """
    hashable = {k: v for k, v in config.items() if k != "pilot_measured"}
    canonical = json.dumps(hashable, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
