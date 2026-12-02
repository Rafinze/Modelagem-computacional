"""Detecção da pluma nos quadros (seção 6 do guia).

Backends:
  yolo        modelo YOLO treinado para a classe "pluma" (ver train.py)
  yoloe       detector de vocabulário aberto guiado por texto (YOLOE, prompt
              "smoke"); não precisa de treino. Usado para PRÉ-ANOTAR quadros, que
              depois são revisados à mão antes de treinar o YOLO. No vídeo de
              teste as confianças ficaram < 0,15: NÃO serve como detector final.
  yolo-world  alternativa de vocabulário aberto (respondeu ainda pior no teste)
  manual      caixas anotadas à mão (arquivos .txt no formato YOLO)
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .config import resolve
from .imgio import imread

_model_cache: dict = {}


def _weights(name: str) -> str:
    """Procura pesos em models/ antes de deixar o Ultralytics baixar."""
    local = resolve("models") / name
    return str(local) if local.exists() else name


def load_detector(cfg: dict):
    dcfg = cfg["detector"]
    backend = dcfg["backend"]
    key = (backend, dcfg.get("weights"), dcfg.get("open_vocab_weights"), dcfg.get("world_weights"))
    if key in _model_cache:
        return _model_cache[key]
    prompts = list(dcfg.get("open_vocab_prompts", ["smoke"]))
    if backend == "yolo":
        from ultralytics import YOLO

        w = resolve(dcfg["weights"])
        if not w.exists():
            raise FileNotFoundError(
                f"Pesos do YOLO não encontrados em {w}. Treine com `python -m pluma train` "
                "ou use detector.backend: yoloe (apenas pré-anotação).")
        model = YOLO(str(w))
    elif backend == "yoloe":
        from ultralytics import YOLOE

        model = YOLOE(_weights(dcfg.get("open_vocab_weights", "yoloe-11s-seg.pt")))
        model.set_classes(prompts, model.get_text_pe(prompts))
    elif backend == "yolo-world":
        from ultralytics import YOLOWorld

        model = YOLOWorld(_weights(dcfg.get("world_weights", "yolov8s-worldv2.pt")))
        model.set_classes(prompts)
    elif backend == "manual":
        model = None
    else:
        raise ValueError(f"detector.backend desconhecido: {backend}")
    _model_cache[key] = model
    return model


def detect_image(model, img, cfg: dict, label_file: Path | None = None) -> list[dict]:
    dcfg = cfg["detector"]
    if dcfg["backend"] == "manual":
        return read_yolo_labels(label_file, img.shape[1], img.shape[0]) if label_file else []
    res = model.predict(img, conf=dcfg.get("conf", 0.25), iou=dcfg.get("iou", 0.5),
                        imgsz=dcfg.get("imgsz", 640), verbose=False)[0]
    out = []
    for b in res.boxes:
        x0, y0, x1, y1 = [float(v) for v in b.xyxy[0].tolist()]
        out.append({"x0": x0, "y0": y0, "x1": x1, "y1": y1,
                    "conf": float(b.conf[0]), "cls": int(b.cls[0])})
    return out


def detect_frames(frames_dir, frames: pd.DataFrame, cfg: dict,
                  labels_dir: Path | None = None) -> pd.DataFrame:
    model = load_detector(cfg)
    rows = []
    for _, fr in frames.iterrows():
        img = imread(str(Path(frames_dir) / fr.file))
        lf = Path(labels_dir) / (Path(fr.file).stem + ".txt") if labels_dir else None
        for k, d in enumerate(detect_image(model, img, cfg, lf)):
            rows.append({"frame_idx": fr.frame_idx, "file": fr.file, "det_id": k, **d})
    cols = ["frame_idx", "file", "det_id", "x0", "y0", "x1", "y1", "conf", "cls"]
    return pd.DataFrame(rows, columns=cols)


def read_yolo_labels(path: Path, W: int, H: int) -> list[dict]:
    out = []
    if path is None or not Path(path).exists():
        return out
    for line in Path(path).read_text().splitlines():
        p = line.split()
        if len(p) < 5:
            continue
        c, xc, yc, w, h = int(p[0]), *map(float, p[1:5])
        out.append({"x0": (xc - w / 2) * W, "y0": (yc - h / 2) * H,
                    "x1": (xc + w / 2) * W, "y1": (yc + h / 2) * H, "conf": 1.0, "cls": c})
    return out


def write_yolo_labels(path: Path, boxes: list[dict], W: int, H: int, cls: int = 0) -> None:
    lines = []
    for b in boxes:
        xc, yc = (b["x0"] + b["x1"]) / 2 / W, (b["y0"] + b["y1"]) / 2 / H
        w, h = (b["x1"] - b["x0"]) / W, (b["y1"] - b["y0"]) / H
        lines.append(f"{cls} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(lines) + ("\n" if lines else ""))
