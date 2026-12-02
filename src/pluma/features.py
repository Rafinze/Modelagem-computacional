"""Atributos visuais a partir de uma máscara binária (seção 7 do guia).

Todas as medidas são APARENTES (projeção na imagem, em pixels). A conversão para
metros só é feita se ``camera.meters_per_pixel`` for informado (calibração).

Convenção de orientação: ângulo do eixo principal em graus, medido a partir da
horizontal da imagem, positivo no sentido anti-horário VISUAL (eixo y para cima).
Faixa (-90, 90]: 0 = pluma deitada (horizontal), 90 = pluma vertical.
"""
from __future__ import annotations

import math

import cv2
import numpy as np


def mask_features(mask: np.ndarray) -> dict | None:
    m = (mask > 0).astype(np.uint8)
    area = int(m.sum())
    if area == 0:
        return None
    H, W = m.shape
    M = cv2.moments(m, binaryImage=True)
    cx, cy = M["m10"] / M["m00"], M["m01"] / M["m00"]
    mu20, mu02, mu11 = M["mu20"] / M["m00"], M["mu02"] / M["m00"], M["mu11"] / M["m00"]
    # eixo principal (coordenadas de imagem, y para baixo) -> converte para y para cima
    theta_img = 0.5 * math.atan2(2 * mu11, mu20 - mu02)
    angle = -math.degrees(theta_img)
    if angle <= -90:
        angle += 180
    # autovalores da covariância -> comprimentos dos eixos e excentricidade
    common = math.sqrt(((mu20 - mu02) / 2) ** 2 + mu11 ** 2)
    l1 = (mu20 + mu02) / 2 + common
    l2 = max((mu20 + mu02) / 2 - common, 0.0)
    ecc = math.sqrt(1 - l2 / l1) if l1 > 0 else 0.0
    ys, xs = np.nonzero(m)
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    width, height = int(x1 - x0 + 1), int(y1 - y0 + 1)
    return {
        "area_px": area,
        "width_px": width,
        "height_px": height,
        "aspect_w_h": width / height,
        "centroid_u": cx,
        "centroid_v": cy,
        "orientation_deg": angle,
        "major_axis_px": 4 * math.sqrt(l1),   # ~ comprimento (2*2 desvios-padrão)
        "minor_axis_px": 4 * math.sqrt(l2),
        "eccentricity": ecc,
        "image_fraction": area / (H * W),
        "bbox_x0": int(x0), "bbox_y0": int(y0), "bbox_x1": int(x1), "bbox_y1": int(y1),
    }


def to_physical(feat: dict, meters_per_pixel: float | None) -> dict:
    """Converte medidas lineares/área para metros quando há calibração."""
    if not meters_per_pixel:
        return {}
    s = meters_per_pixel
    return {
        "area_m2": feat["area_px"] * s * s,
        "width_m": feat["width_px"] * s,
        "height_m": feat["height_px"] * s,
    }


def box_iou(a, b) -> float:
    """IoU entre caixas [x0, y0, x1, y1]."""
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix1 - ix0), max(0.0, iy1 - iy0)
    inter = iw * ih
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a > 0, b > 0
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else 1.0
