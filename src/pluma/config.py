"""Leitura da configuração e resolução de caminhos relativos à raiz do repositório."""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]


def deep_update(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_update(out[k], v)
        else:
            out[k] = v
    return out


def load_config(path: str | Path = "configs/default.yaml", overrides: dict | None = None) -> dict:
    """Carrega um YAML. Um arquivo pode herdar de outro com a chave ``base``."""
    path = resolve(path)
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    if "base" in cfg:
        parent = load_config(cfg.pop("base"))
        cfg = deep_update(parent, cfg)
    cfg = deep_update(cfg, overrides or {})
    cfg["_config_path"] = str(path)
    return cfg


def resolve(p: str | Path) -> Path:
    """Caminhos relativos são relativos à raiz do repositório (ou à pasta atual,
    se o arquivo existir lá)."""
    p = Path(p)
    if p.is_absolute():
        return p
    if not (ROOT / p).exists() and (Path.cwd() / p).exists():
        return (Path.cwd() / p).resolve()
    return ROOT / p


def get(cfg: dict, dotted: str, default: Any = None) -> Any:
    cur: Any = cfg
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return default
        cur = cur[part]
    return cur
