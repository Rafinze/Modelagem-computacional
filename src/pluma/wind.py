"""Convenções do vento e projeção no plano da imagem (seção 9 do guia).

Convenções (ERA5 / meteorologia):
  u  > 0  vento soprando PARA leste       (m/s)
  v  > 0  vento soprando PARA norte       (m/s)
  direção meteorológica = de ONDE o vento vem, graus a partir do Norte, horário.
      dir_from = (270 - atan2(v, u)) mod 360
  direção "para onde" = dir_from + 180.

Projeção na imagem: se a câmera aponta para o azimute ``az`` (0 = N, 90 = L),
  vetor "direita da imagem" no plano horizontal  r = ( cos az, -sin az)  (L, N)
  vetor "para dentro da cena"                    f = ( sin az,  cos az)
  componente do vento para a DIREITA da imagem   w_r = u cos az - v sin az
  componente afastando-se da câmera              w_f = u sin az + v cos az

Só w_r produz deslocamento horizontal visível; w_f produz apenas mudança de
escala/perspectiva. O deslocamento vertical na imagem é dominado pelo empuxo
(ascensão da pluma), não pelo vento horizontal, e por isso não é comparado.
"""
from __future__ import annotations

import math

import numpy as np


def uv_to_speed_dir(u, v):
    u, v = np.asarray(u, float), np.asarray(v, float)
    speed = np.hypot(u, v)
    dir_from = (270.0 - np.degrees(np.arctan2(v, u))) % 360.0
    return speed, dir_from


def speed_dir_to_uv(speed, dir_from_deg):
    s, d = np.asarray(speed, float), np.radians(np.asarray(dir_from_deg, float))
    return -s * np.sin(d), -s * np.cos(d)


def project_to_image(u, v, azimuth_deg: float):
    a = math.radians(azimuth_deg)
    u, v = np.asarray(u, float), np.asarray(v, float)
    w_right = u * math.cos(a) - v * math.sin(a)
    w_forward = u * math.sin(a) + v * math.cos(a)
    return w_right, w_forward


def compare_direction(du_px: np.ndarray, w_right: float, w_forward: float,
                      min_ratio: float = 0.3) -> dict:
    """Compara o sinal do deslocamento horizontal da pluma (du, + = direita) com o
    sinal da componente do vento na direção da direita da imagem.

    Retorna a fração de passos com sinal concordante. Se o vento for quase
    paralelo à linha de visada (|w_r| pequeno frente a |w_f|), o teste é
    marcado como inconclusivo.
    """
    du = np.asarray(du_px, float)
    du = du[np.isfinite(du) & (np.abs(du) > 0)]
    speed = math.hypot(w_right, w_forward)
    ratio = abs(w_right) / speed if speed > 0 else 0.0
    res = {
        "wind_right_ms": float(w_right), "wind_forward_ms": float(w_forward),
        "cross_view_ratio": ratio, "n_steps": int(du.size),
    }
    if du.size == 0:
        res.update(status="sem deslocamentos válidos", agreement=np.nan)
        return res
    agree = float(np.mean(np.sign(du) == np.sign(w_right)))
    res["agreement"] = agree
    res["mean_du_px"] = float(du.mean())
    res["status"] = ("inconclusivo: vento quase paralelo à visada"
                     if ratio < min_ratio else
                     ("compatível" if agree >= 0.6 else
                      "incompatível" if agree <= 0.4 else "misto"))
    return res
