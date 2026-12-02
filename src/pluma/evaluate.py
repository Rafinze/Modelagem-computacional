"""Métricas de avaliação (perguntas de pesquisa 1, 2 e 5).

- Detecção: precisão, revocação e F1 a IoU ≥ 0,5 contra caixas de referência
  (anotação manual ou gabarito sintético), casamento guloso por confiança.
- Segmentação: IoU e Dice entre máscara prevista e máscara de referência.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .features import box_iou


def match_boxes(pred: list[dict], gt: list[dict], thr: float = 0.5) -> tuple[int, int, int, list]:
    pred = sorted(pred, key=lambda d: -d.get("conf", 1.0))
    used = set()
    tp, ious = 0, []
    for p in pred:
        best, bj = 0.0, -1
        for j, g in enumerate(gt):
            if j in used:
                continue
            iou = box_iou([p["x0"], p["y0"], p["x1"], p["y1"]], [g["x0"], g["y0"], g["x1"], g["y1"]])
            if iou > best:
                best, bj = iou, j
        if best >= thr:
            tp += 1
            used.add(bj)
            ious.append(best)
    fp = len(pred) - tp
    fn = len(gt) - tp
    return tp, fp, fn, ious


def detection_metrics(per_image: list[tuple[list[dict], list[dict]]], thr: float = 0.5) -> dict:
    TP = FP = FN = 0
    ious = []
    for pred, gt in per_image:
        tp, fp, fn, io = match_boxes(pred, gt, thr)
        TP, FP, FN = TP + tp, FP + fp, FN + fn
        ious += io
    P = TP / (TP + FP) if TP + FP else float("nan")
    R = TP / (TP + FN) if TP + FN else float("nan")
    F1 = 2 * P * R / (P + R) if P and R and (P + R) else float("nan")
    return {"tp": TP, "fp": FP, "fn": FN, "precision": P, "recall": R, "f1": F1,
            "mean_iou_matched": float(np.mean(ious)) if ious else float("nan"), "images": len(per_image)}


def seg_metrics(pred: np.ndarray, gt: np.ndarray) -> dict:
    p, g = pred > 0, gt > 0
    inter = np.logical_and(p, g).sum()
    union = np.logical_or(p, g).sum()
    s = p.sum() + g.sum()
    return {"iou": float(inter / union) if union else 1.0,
            "dice": float(2 * inter / s) if s else 1.0,
            "area_ratio": float(p.sum() / g.sum()) if g.sum() else float("nan")}


def summarize(df: pd.DataFrame, cols: list[str]) -> dict:
    out = {}
    for c in cols:
        if c in df and df[c].notna().any():
            out[f"{c}_mean"] = float(df[c].mean())
            out[f"{c}_median"] = float(df[c].median())
            out[f"{c}_std"] = float(df[c].std())
    return out
