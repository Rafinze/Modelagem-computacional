"""Registro de experimentos (seção 10 do guia: reprodutibilidade).

Cada execução de um passo cria ``runs/<passo>_<timestamp>/`` contendo:
  - config.yaml  : cópia exata da configuração usada
  - run.json     : versão do código (commit git), versões de bibliotecas, semente,
                   parâmetros, métricas e arquivos gerados
e acrescenta uma linha em ``runs/experimentos.csv``.
"""
from __future__ import annotations

import csv
import datetime as dt
import json
import platform
import random
import subprocess
from pathlib import Path

import numpy as np
import yaml

from .config import ROOT, resolve


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:
        pass


def git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=10,
        )
        commit = out.stdout.strip() or "sem-commit"
        dirty = subprocess.run(
            ["git", "-C", str(ROOT), "status", "--porcelain", "--", "src", "configs"],
            capture_output=True, text=True, timeout=10,
        ).stdout.strip()
        return commit + ("-modificado" if dirty else "")
    except Exception:
        return "desconhecido"


def lib_versions() -> dict:
    vers = {"python": platform.python_version()}
    for mod in ["numpy", "cv2", "torch", "ultralytics", "xarray", "scipy", "pandas"]:
        try:
            m = __import__(mod)
            vers[mod] = getattr(m, "__version__", "?")
        except ImportError:
            pass
    return vers


class Run:
    """Contexto de uma execução: ``with Run(cfg, "detect") as run: ...``"""

    def __init__(self, cfg: dict, step: str, params: dict | None = None):
        self.cfg = cfg
        self.step = step
        self.params = params or {}
        self.metrics: dict = {}
        self.artifacts: list[str] = []
        stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
        self.dir = resolve(cfg.get("paths", {}).get("runs", "runs")) / f"{step}_{stamp}"
        self.started = dt.datetime.now()

    def __enter__(self) -> "Run":
        self.dir.mkdir(parents=True, exist_ok=True)
        set_seed(int(self.cfg.get("seed", 42)))
        clean = {k: v for k, v in self.cfg.items() if not k.startswith("_")}
        with open(self.dir / "config.yaml", "w", encoding="utf-8") as f:
            yaml.safe_dump(clean, f, allow_unicode=True, sort_keys=False)
        return self

    def log_metric(self, **kw) -> None:
        self.metrics.update({k: _plain(v) for k, v in kw.items()})

    def add_artifact(self, path: str | Path) -> None:
        p = Path(path)
        try:
            p = p.resolve().relative_to(ROOT)
        except ValueError:
            pass
        self.artifacts.append(str(p).replace("\\", "/"))

    def __exit__(self, exc_type, exc, tb) -> None:
        info = {
            "step": self.step,
            "status": "erro" if exc else "ok",
            "error": repr(exc) if exc else None,
            "started": self.started.isoformat(timespec="seconds"),
            "duration_s": round((dt.datetime.now() - self.started).total_seconds(), 2),
            "git_commit": git_commit(),
            "config_file": _plain(self.cfg.get("_config_path")),
            "seed": self.cfg.get("seed"),
            "libs": lib_versions(),
            "params": {k: _plain(v) for k, v in self.params.items()},
            "metrics": self.metrics,
            "artifacts": self.artifacts,
        }
        with open(self.dir / "run.json", "w", encoding="utf-8") as f:
            json.dump(info, f, indent=2, ensure_ascii=False)
        index = self.dir.parent / "experimentos.csv"
        new = not index.exists()
        with open(index, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["run", "step", "status", "git_commit", "config", "duration_s", "metrics"])
            w.writerow([self.dir.name, self.step, info["status"], info["git_commit"],
                        info["config_file"], info["duration_s"], json.dumps(self.metrics, ensure_ascii=False)])


def _plain(v):
    """Converte para tipos JSON e troca caminhos absolutos por relativos à raiz
    (o registro vai para o repositório: não deve conter o caminho da máquina local)."""
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, Path):
        v = str(v)
    if isinstance(v, str):
        for root in (str(ROOT), str(ROOT).replace("\\", "/")):
            v = v.replace(root + "\\", "").replace(root + "/", "").replace(root, ".")
        return v
    if isinstance(v, dict):
        return {k: _plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    return v
