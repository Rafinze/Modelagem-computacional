"""Associação temporal das detecções e deslocamento aparente (seção 8 do guia).

1. Associação: entre quadros, cada trilha ativa é associada a no máximo uma
   detecção (algoritmo húngaro) com custo = distância entre centroides
   normalizada pela diagonal; um par só é aceito se a distância for pequena OU
   se as caixas se sobrepõem (IoU mínimo). Trilhas sem detecção por mais de
   ``max_gap_frames`` são encerradas: a lacuna é registrada, não interpolada.

2. Deslocamento aparente: com centroides c_t = (u_t, v_t) em pixels,
       Δc_t = c_{t+1} - c_t
   calculado sobre os centroides ESTABILIZADOS (movimento da câmera removido,
   ver camera_motion.py). Nenhuma conversão para m/s é feita sem calibração.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from .features import box_iou


def associate(dets: pd.DataFrame, diag: float, max_dist_frac: float = 0.25,
              min_iou: float = 0.05, max_gap: int = 5) -> pd.DataFrame:
    """Atribui ``track_id`` a cada detecção. ``max_gap`` em unidades de frame_idx."""
    dets = dets.sort_values(["frame_idx", "det_id"]).reset_index(drop=True).copy()
    dets["track_id"] = -1
    tracks: list[dict] = []  # {id, frame, box, c}
    next_id = 0
    for frame, grp in dets.groupby("frame_idx", sort=True):
        active = [t for t in tracks if frame - t["frame"] <= max_gap]
        idxs = list(grp.index)
        assigned = {}
        if active and idxs:
            C = np.full((len(active), len(idxs)), 1e6)
            for i, t in enumerate(active):
                for j, k in enumerate(idxs):
                    r = dets.loc[k]
                    box = [r.bbox_x0, r.bbox_y0, r.bbox_x1, r.bbox_y1]
                    d = math.hypot(r.centroid_u - t["c"][0], r.centroid_v - t["c"][1]) / diag
                    iou = box_iou(t["box"], box)
                    if d <= max_dist_frac or iou >= min_iou:
                        C[i, j] = d - 0.5 * iou
            ri, ci = linear_sum_assignment(C)
            for i, j in zip(ri, ci):
                if C[i, j] < 1e5:
                    assigned[idxs[j]] = active[i]
        for k in idxs:
            r = dets.loc[k]
            box = [r.bbox_x0, r.bbox_y0, r.bbox_x1, r.bbox_y1]
            t = assigned.get(k)
            if t is None:
                t = {"id": next_id}
                next_id += 1
                tracks.append(t)
            t.update(frame=frame, box=box, c=(r.centroid_u, r.centroid_v))
            dets.loc[k, "track_id"] = t["id"]
    return dets


def main_track(dets: pd.DataFrame) -> int | None:
    """Trilha principal = maior soma de área (pluma mais persistente e maior)."""
    if dets.empty:
        return None
    return int(dets.groupby("track_id")["area_px"].sum().idxmax())


def cumulative_transforms(frame_ids: list[int], pair_motion: dict) -> dict:
    """T[f] (3x3) leva coordenadas do 1º quadro para o quadro f.
    ``pair_motion[(a, b)]`` = matriz 2x3 de a -> b para quadros consecutivos."""
    T = {frame_ids[0]: np.eye(3)}
    for a, b in zip(frame_ids[:-1], frame_ids[1:]):
        M = pair_motion.get((a, b))
        M3 = np.eye(3) if M is None else np.vstack([M, [0, 0, 1]])
        T[b] = M3 @ T[a]
    return T


def displacements(track: pd.DataFrame, fps: float, max_gap: int,
                  transforms: dict | None = None) -> pd.DataFrame:
    """Tabela de Δc entre observações consecutivas de uma trilha.

    Colunas: du, dv (pixels, v para baixo), dt_s, vel_u/vel_v (px/s),
    direction_deg (0 = direita, 90 = para cima na imagem), gap (bool).
    """
    tr = track.sort_values("frame_idx").reset_index(drop=True)
    stab = []
    for _, r in tr.iterrows():
        u, v = r.centroid_u, r.centroid_v
        if transforms is not None and r.frame_idx in transforms:
            p = np.linalg.inv(transforms[r.frame_idx]) @ np.array([u, v, 1.0])
            u, v = p[0], p[1]
        stab.append((u, v))
    tr["u_stab"], tr["v_stab"] = [s[0] for s in stab], [s[1] for s in stab]
    rows = []
    for i in range(len(tr) - 1):
        a, b = tr.iloc[i], tr.iloc[i + 1]
        df = int(b.frame_idx - a.frame_idx)
        gap = df > max_gap
        dt_s = df / fps
        du = b.u_stab - a.u_stab
        dv = b.v_stab - a.v_stab
        rows.append({
            "frame_a": int(a.frame_idx), "frame_b": int(b.frame_idx), "dt_s": dt_s, "gap": gap,
            "du_px": np.nan if gap else du, "dv_px": np.nan if gap else dv,
            "du_raw_px": np.nan if gap else b.centroid_u - a.centroid_u,
            "dv_raw_px": np.nan if gap else b.centroid_v - a.centroid_v,
            "vel_u_px_s": np.nan if gap else du / dt_s,
            "vel_v_px_s": np.nan if gap else dv / dt_s,
            "direction_deg": np.nan if gap else math.degrees(math.atan2(-dv, du)),
            "d_area_px": np.nan if gap else b.area_px - a.area_px,
            "d_orientation_deg": np.nan if gap else _ang_diff(b.orientation_deg, a.orientation_deg),
        })
    return pd.DataFrame(rows)


def net_displacement(track: pd.DataFrame, transforms: dict | None = None) -> dict:
    """Deslocamento líquido entre a primeira e a última observação (estabilizado)."""
    tr = track.sort_values("frame_idx")
    a, b = tr.iloc[0], tr.iloc[-1]

    def stab(r):
        if transforms is not None and r.frame_idx in transforms:
            p = np.linalg.inv(transforms[r.frame_idx]) @ np.array([r.centroid_u, r.centroid_v, 1.0])
            return p[0], p[1]
        return r.centroid_u, r.centroid_v

    (ua, va), (ub, vb) = stab(a), stab(b)
    du, dv = ub - ua, vb - va
    return {"du_px": du, "dv_px": dv, "direction_deg": math.degrees(math.atan2(-dv, du)),
            "frames": int(b.frame_idx - a.frame_idx)}


def _ang_diff(a: float, b: float) -> float:
    """Diferença de orientações de eixo (período 180°)."""
    d = (a - b + 90) % 180 - 90
    return d
