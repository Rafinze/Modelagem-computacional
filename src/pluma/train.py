"""Treinamento e avaliação do detector YOLO (seção 6 do guia).

Registra versão do Ultralytics, modelo base, resolução, épocas, semente e
parâmetros de aumento de dados; avalia no conjunto de TESTE (nunca usado no
ajuste) e salva imagens com anotações x predições para inspeção.
"""
from __future__ import annotations

import shutil
from pathlib import Path

from .config import resolve
from .explog import Run


def train(cfg: dict, data_yaml: str | None = None, weights_out: str | None = None,
          epochs: int | None = None, imgsz: int | None = None, name: str = "pluma") -> dict:
    from ultralytics import YOLO

    t = cfg["train"]
    data_yaml = str(resolve(data_yaml or t["data_yaml"]))
    weights_out = resolve(weights_out or cfg["detector"]["weights"])
    params = {"data": data_yaml, "base_model": t["base_model"], "epochs": epochs or t["epochs"],
              "imgsz": imgsz or t["imgsz"], "batch": t["batch"], "seed": cfg["seed"],
              "patience": t["patience"], "device": t["device"], **t.get("augment", {})}
    with Run(cfg, "train", params) as run:
        model = YOLO(t["base_model"])
        res = model.train(data=data_yaml, epochs=params["epochs"], imgsz=params["imgsz"],
                          batch=t["batch"], seed=cfg["seed"], deterministic=True, patience=t["patience"],
                          device=t["device"], project=str(run.dir), name=name, exist_ok=True,
                          plots=True, verbose=False, workers=0, **t.get("augment", {}))
        best = Path(res.save_dir) / "weights" / "best.pt"
        weights_out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best, weights_out)
        run.add_artifact(weights_out)
        # avaliação no conjunto de teste
        tm = YOLO(str(weights_out))
        val = tm.val(data=data_yaml, split="test", imgsz=params["imgsz"], device=t["device"],
                     project=str(run.dir), name="teste", exist_ok=True, plots=True, verbose=False,
                     workers=0)
        metrics = {"test_mAP50": float(val.box.map50), "test_mAP50_95": float(val.box.map),
                   "test_precision": float(val.box.mp), "test_recall": float(val.box.mr)}
        run.log_metric(**metrics, weights=str(weights_out), save_dir=str(res.save_dir))
        print(f"[train] pesos -> {weights_out}\n[train] teste: {metrics}")
    return metrics
