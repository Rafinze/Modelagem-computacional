"""Segmentadores no vídeo real com as caixas anotadas à mão (isola o erro do segmentador).

Uso:  python scripts/validar_video.py [--config configs/default.yaml]

Para cada quadro com máscara de referência (data/annotations/<video>/masks/), roda SAM e
GrabCut a partir da caixa anotada (data/annotations/<video>/labels/) e mede IoU, Dice e razão
de área. Assim o erro do segmentador fica separado do erro do detector.

Saída: outputs/<video>/validacao_segmentadores.csv e um resumo na tela.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pluma.config import load_config, resolve  # noqa: E402
from pluma.detect import read_yolo_labels  # noqa: E402
from pluma.evaluate import seg_metrics  # noqa: E402
from pluma.imgio import imread  # noqa: E402
from pluma.metadata import VideoMeta  # noqa: E402
from pluma.segment import segment_boxes  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/default.yaml")
cfg = load_config(ap.parse_args().config)
vid = VideoMeta.load(cfg["video"]["metadata"]).video_id
ann = resolve("data/annotations") / vid
frames = resolve(cfg["paths"]["frames"]) / vid
rows = []
for mp in sorted((ann / "masks").glob("*.png")):
    img = imread(frames / f"{mp.stem}.jpg")
    gt = (imread(mp, 0) > 127).astype(np.uint8)
    boxes = read_yolo_labels(ann / "labels" / f"{mp.stem}.txt", img.shape[1], img.shape[0])
    if not boxes:
        continue
    for seg in ("sam", "grabcut"):
        c = {**cfg, "segmenter": {**cfg["segmenter"], "backend": seg}}
        ms = segment_boxes(img, [{**b, "conf": 1.0} for b in boxes], c)
        m = np.maximum.reduce(ms).astype(np.uint8) if ms else np.zeros_like(gt)
        rows.append({"quadro": mp.stem, "segmentador": seg, **seg_metrics((m > 0).astype(np.uint8), gt)})
df = pd.DataFrame(rows)
out = resolve(cfg["paths"]["outputs"]) / vid
out.mkdir(parents=True, exist_ok=True)
df.to_csv(out / "validacao_segmentadores.csv", index=False)
print(df.pivot(index="quadro", columns="segmentador", values="iou").round(3))
print(df.groupby("segmentador")[["iou", "dice", "area_ratio"]].agg(["mean", "median"]).round(3))
