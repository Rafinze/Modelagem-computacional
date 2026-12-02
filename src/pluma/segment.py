"""Segmentação assistida a partir das caixas do detector (seção 7 do guia).

  sam      SAM/MobileSAM (Ultralytics) com a caixa como prompt.
  grabcut  segmentação clássica (OpenCV GrabCut) inicializada pela caixa.

A máscara automática é uma PROPOSTA a revisar. Máscaras revisadas à mão podem
ser colocadas em ``data/annotations/<video_id>/masks/<quadro>.png`` e são usadas
no lugar da automática (ver pipeline.segment_step) e na avaliação (IoU).
"""
from __future__ import annotations

import cv2
import numpy as np

from .config import resolve

_sam = {}


def segment_boxes(img: np.ndarray, boxes: list[dict], cfg: dict) -> list[np.ndarray]:
    backend = cfg["segmenter"]["backend"]
    if not boxes:
        return []
    if backend == "sam":
        masks = _sam_masks(img, boxes, cfg)
    elif backend == "grabcut":
        masks = [_grabcut(img, b) for b in boxes]
    else:
        raise ValueError(f"segmenter.backend desconhecido: {backend}")
    min_area = cfg["segmenter"].get("min_area_px", 50)
    return [clean_mask(m, b, min_area) for m, b in zip(masks, boxes)]


def _sam_masks(img, boxes, cfg):
    from ultralytics import SAM

    w = cfg["segmenter"].get("sam_weights", "mobile_sam.pt")
    if w not in _sam:
        local = resolve("models") / w
        _sam[w] = SAM(str(local) if local.exists() else w)
    model = _sam[w]
    bb = [[b["x0"], b["y0"], b["x1"], b["y1"]] for b in boxes]
    res = model(img, bboxes=bb, verbose=False)[0]
    if res.masks is None:
        return [np.zeros(img.shape[:2], np.uint8) for _ in boxes]
    data = res.masks.data.cpu().numpy()
    out = []
    for k in range(len(boxes)):
        m = data[k] if k < len(data) else np.zeros(img.shape[:2])
        if m.shape != img.shape[:2]:
            m = cv2.resize(m.astype(np.float32), (img.shape[1], img.shape[0])) > 0.5
        out.append(m.astype(np.uint8))
    return out


def _grabcut(img, b, iters: int = 5):
    H, W = img.shape[:2]
    x0, y0 = int(max(0, b["x0"])), int(max(0, b["y0"]))
    x1, y1 = int(min(W - 1, b["x1"])), int(min(H - 1, b["y1"]))
    if x1 - x0 < 5 or y1 - y0 < 5:
        return np.zeros((H, W), np.uint8)
    mask = np.zeros((H, W), np.uint8)
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(img, mask, (x0, y0, x1 - x0, y1 - y0), bgd, fgd, iters, cv2.GC_INIT_WITH_RECT)
    except cv2.error:
        return np.zeros((H, W), np.uint8)
    return np.isin(mask, [cv2.GC_FGD, cv2.GC_PR_FGD]).astype(np.uint8)


def clean_mask(mask: np.ndarray, box: dict, min_area: int = 50) -> np.ndarray:
    """Restringe à caixa (com folga), fecha buracos pequenos e remove fragmentos."""
    H, W = mask.shape
    pad = 0.05 * max(box["x1"] - box["x0"], box["y1"] - box["y0"])
    x0, y0 = int(max(0, box["x0"] - pad)), int(max(0, box["y0"] - pad))
    x1, y1 = int(min(W, box["x1"] + pad)), int(min(H, box["y1"] + pad))
    m = np.zeros_like(mask, np.uint8)
    m[y0:y1, x0:x1] = (mask[y0:y1, x0:x1] > 0)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    keep = np.zeros_like(m)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            keep[lab == i] = 1
    return keep
