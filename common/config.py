"""YAML config helpers."""
from __future__ import annotations

import copy
from pathlib import Path


def load_yaml(path) -> dict:
    import yaml
    with open(Path(path), "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def deep_merge(a: dict, b: dict) -> dict:
    """Return a new dict: b overrides a, recursing into nested dicts."""
    out = copy.deepcopy(a) if a else {}
    for k, v in (b or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out
