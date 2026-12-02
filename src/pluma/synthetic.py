"""Pluma sintética gerada pelo modelo gaussiano + Beer-Lambert (dados de verificação).

Para que serve: o vídeo real não tem "gabarito". Com um vídeo sintético em que
todos os parâmetros são CONHECIDOS (σz(x), direção do vento, movimento da câmera,
posição da pluma) podemos verificar se cada etapa do pipeline recupera esses
valores. Os dados sintéticos NÃO substituem o vídeo real: servem para testar o
código e quantificar erros do método.

Modelo de formação da imagem (câmera vendo a pluma de lado):
  τ(x,z) = κ · Q / (√(2π) U σz(x)) · exp(-(z-H(x))²/2σz²)    (sem reflexão no solo)
  σz(x)  = a · x^b                        (lei de potência, tipo Pasquill-Gifford)
  I      = I0 · exp(-τ) + S · (1 - exp(-τ))   (absorção + radiância própria da fumaça)
seguido de codificação gamma, ruído e compressão JPEG.

A pluma avança com o vento: o comprimento visível cresce como U_img·t, o que
desloca o centroide na direção do vento projetada na imagem.
"""
from __future__ import annotations

import datetime as dt
import math
from pathlib import Path

import cv2

from .imgio import imread, imwrite
import numpy as np
import pandas as pd
import yaml


# --------------------------------------------------------------- cenário
def sky_background(H: int, W: int, rng: np.random.Generator, clouds: int = 3,
                   ground_frac: float = 0.25) -> np.ndarray:
    """Fundo linear (0-1) em RGB: céu em gradiente, nuvens (confusores) e solo."""
    yy = np.linspace(0, 1, H)[:, None]
    top = np.array([0.18, 0.35, 0.75]) * rng.uniform(0.8, 1.1)
    bot = np.array([0.55, 0.65, 0.85]) * rng.uniform(0.9, 1.1)
    img = np.ones((H, W, 3)) * (top * (1 - yy[..., None]) + bot * yy[..., None])
    for _ in range(clouds):
        cx, cy = rng.uniform(0, W), rng.uniform(0, H * (1 - ground_frac) * 0.7)
        sx, sy = rng.uniform(0.05, 0.2) * W, rng.uniform(0.02, 0.06) * H
        X, Y = np.meshgrid(np.arange(W), np.arange(H))
        blob = np.exp(-0.5 * (((X - cx) / sx) ** 2 + ((Y - cy) / sy) ** 2))
        noise = cv2.GaussianBlur(rng.random((H, W)), (0, 0), 6)
        blob = np.clip(blob * (0.7 + 0.6 * noise), 0, 1) * rng.uniform(0.5, 0.9)
        img = img * (1 - blob[..., None]) + blob[..., None] * 0.95
    g0 = int(H * (1 - ground_frac))
    ground = np.array([0.30, 0.22, 0.12]) * rng.uniform(0.7, 1.2)
    tex = cv2.GaussianBlur(rng.random((H - g0, W)), (0, 0), 2)
    img[g0:] = ground * (0.7 + 0.6 * tex[..., None])
    return np.clip(img, 0, 1)


def plume_tau(H: int, W: int, src_u: float, src_v: float, a: float, b: float,
              length_px: float, direction: int = 1, tau_peak: float = 2.0,
              rise_px: float = 0.0, turb: np.ndarray | None = None) -> np.ndarray:
    """Campo τ(u,v) de uma pluma gaussiana vista de lado (eixo horizontal ±u).

    ``direction`` = +1 pluma vai para a direita, -1 para a esquerda.
    ``length_px`` limita o comprimento (frente da pluma avançando com o vento).
    """
    u = np.arange(W)[None, :].astype(float)
    v = np.arange(H)[:, None].astype(float)
    x = (u - src_u) * direction
    xpos = np.clip(x, 1.0, None)
    sig = a * xpos ** b
    # linha central sobe levemente (empuxo) -> H(x)
    zc = src_v - rise_px * (1 - np.exp(-xpos / 80.0))
    ref = a * 50.0 ** b  # τ de pico = tau_peak a 50 px da fonte
    amp = tau_peak * ref / sig  # ∝ 1/σz (conservação de massa)
    tau = amp * np.exp(-0.5 * ((v - zc) / sig) ** 2)
    front = 0.5 * (1 + np.tanh((length_px - x) / 15.0))
    tau = tau * front * (x > 0)
    if turb is not None:
        tau = tau * turb
    return tau


def compose(bg_lin: np.ndarray, tau: np.ndarray, smoke_rgb=(0.35, 0.33, 0.32)) -> np.ndarray:
    T = np.exp(-tau)[..., None]
    return bg_lin * T + np.array(smoke_rgb) * (1 - T)


def to_bgr8(img_lin: np.ndarray, gamma: float, rng: np.random.Generator, noise: float = 0.01) -> np.ndarray:
    enc = np.power(np.clip(img_lin, 0, 1), 1 / gamma)
    enc = enc + rng.normal(0, noise, enc.shape)
    return (np.clip(enc, 0, 1)[..., ::-1] * 255).astype(np.uint8)


# ------------------------------------------------------------- vídeo
def make_video(out_dir: Path, seconds: float = 8.0, fps: int = 15, W: int = 640, H: int = 480,
               a: float = 0.6, b: float = 0.75, wind_dir_from: float = 270.0,
               camera_azimuth: float = 0.0, wind_px_s: float = 40.0,
               jitter_px: float = 3.0, seed: int = 0, gamma: float = 2.2) -> dict:
    """Gera vídeo MP4 + metadados + gabarito por quadro (máscara e τ verdadeiros)."""
    from .wind import project_to_image, speed_dir_to_uv

    rng = np.random.default_rng(seed)
    out_dir = Path(out_dir)
    (out_dir / "gt_masks").mkdir(parents=True, exist_ok=True)
    u_w, v_w = speed_dir_to_uv(5.0, wind_dir_from)
    w_right, _ = project_to_image(u_w, v_w, camera_azimuth)
    direction = 1 if w_right >= 0 else -1
    margin = 60
    big = sky_background(H + 2 * margin, W + 2 * margin, rng)
    src_u = (0.15 * W if direction > 0 else 0.85 * W) + margin
    src_v = 0.55 * H + margin
    n = int(seconds * fps)
    vw = cv2.VideoWriter(str(out_dir / "synthetic.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    rows = []
    cam = np.zeros(2)
    turb_base = rng.random((H + 2 * margin, W + 2 * margin))
    for k in range(n):
        t = k / fps
        length = 60 + wind_px_s * t
        shift = np.array([t * 25.0, t * 10.0])
        turb = cv2.GaussianBlur(np.roll(turb_base, (int(shift[1]), int(shift[0] * direction)), (0, 1)), (0, 0), 7)
        turb = 0.75 + 0.5 * (turb - turb.min()) / (np.ptp(turb) + 1e-9)
        tau = plume_tau(H + 2 * margin, W + 2 * margin, src_u, src_v, a, b, length, direction,
                        tau_peak=6.0, rise_px=25.0, turb=turb)
        img = compose(big, tau)
        # câmera na mão: passeio aleatório suave
        cam = 0.9 * cam + rng.normal(0, jitter_px, 2)
        ox, oy = int(round(margin + cam[0])), int(round(margin + cam[1]))
        ox, oy = np.clip(ox, 0, 2 * margin), np.clip(oy, 0, 2 * margin)
        crop = img[oy:oy + H, ox:ox + W]
        tau_c = tau[oy:oy + H, ox:ox + W]
        frame = to_bgr8(crop, gamma, rng)
        frame = cv2.imdecode(cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])[1], 1)
        vw.write(frame)
        gt = (tau_c > 0.05).astype(np.uint8)
        imwrite(str(out_dir / "gt_masks" / f"synthetic_f{k:06d}.png"), gt * 255)
        np.save(out_dir / "gt_masks" / f"synthetic_f{k:06d}_tau.npy", tau_c.astype(np.float16))
        rows.append({"frame_idx": k, "cam_dx": ox - margin, "cam_dy": oy - margin,
                     "src_u_img": src_u - ox, "src_v_img": src_v - oy, "plume_len_px": length})
    vw.release()
    truth = {
        "sigma_a": a, "sigma_b": b, "direction_in_image": "direita" if direction > 0 else "esquerda",
        "wind_dir_from_deg": wind_dir_from, "camera_azimuth_deg": camera_azimuth,
        "wind_right_component_sign": int(np.sign(w_right)), "fps": fps, "frames": n,
        "gamma": gamma, "wind_px_s_front": wind_px_s,
    }
    pd.DataFrame(rows).to_csv(out_dir / "ground_truth_frames.csv", index=False)
    (out_dir / "ground_truth.yaml").write_text(yaml.safe_dump(truth, allow_unicode=True, sort_keys=False),
                                               encoding="utf-8")
    meta = {
        "video_id": "synthetic",
        "file": str((out_dir / "synthetic.mp4").as_posix()),
        "source": {"type": "sintético (modelo gaussiano + Beer-Lambert)", "author": "pluma.synthetic",
                   "notes": "Vídeo de verificação. Local e hora fictícios mas plausíveis."},
        "recording": {"start_local": "2026-08-20T14:00:00", "timezone": "America/Sao_Paulo",
                      "time_source": "definido no gerador", "time_uncertainty_min": 0},
        "location": {"lat": -23.2237, "lon": -45.9009, "uncertainty_m": 0,
                     "location_source": "definido no gerador",
                     "description": "São José dos Campos/SP (ponto fictício para teste)"},
        "camera": {"device": "sintética", "azimuth_deg": camera_azimuth, "handheld": True,
                   "resolution": [W, H], "fps": fps},
        "conditions": {"daylight": True, "sky": "nuvens sintéticas", "plume_type": "pluma gaussiana",
                       "confounders": ["nuvens"]},
    }
    (out_dir / "video_metadata.yaml").write_text(yaml.safe_dump(meta, allow_unicode=True, sort_keys=False),
                                                 encoding="utf-8")
    write_synthetic_era5(out_dir / "era5_sintetico.nc", meta["location"]["lat"], meta["location"]["lon"],
                         wind_dir_from, speed=5.0)
    return truth


def write_synthetic_era5(path: Path, lat: float, lon: float, dir_from: float, speed: float = 5.0) -> None:
    """NetCDF no formato do ERA5 (u10, v10, t2m em grade 0,25°, horário) com o vento
    VERDADEIRO do cenário sintético. Serve para testar a etapa ERA5 com resposta conhecida
    (o ERA5 real de um local/horário fictício não teria relação com a cena simulada)."""
    import xarray as xr

    from .wind import speed_dir_to_uv

    u, v = speed_dir_to_uv(speed, dir_from)
    t = pd.date_range("2026-08-20T15:00", periods=5, freq="h")
    lats = np.round(np.arange(round(lat * 4) / 4 + 0.5, round(lat * 4) / 4 - 0.75, -0.25), 2)
    lons = np.round(np.arange(round(lon * 4) / 4 - 0.5, round(lon * 4) / 4 + 0.75, 0.25), 2)
    shape = (len(t), len(lats), len(lons))
    ds = xr.Dataset({"u10": (("valid_time", "latitude", "longitude"), np.full(shape, float(u))),
                     "v10": (("valid_time", "latitude", "longitude"), np.full(shape, float(v))),
                     "t2m": (("valid_time", "latitude", "longitude"), np.full(shape, 298.15))},
                    coords={"valid_time": t, "latitude": lats, "longitude": lons},
                    attrs={"source": "ERA5 SINTÉTICO (pluma.synthetic) - vento verdadeiro do cenário"})
    ds.to_netcdf(path, engine="h5netcdf")


# ---------------------------------------------------------- dataset YOLO
def make_dataset(out_dir: Path, n_images: int = 300, W: int = 416, H: int = 320, seed: int = 0,
                 neg_frac: float = 0.25, gamma: float = 2.2) -> Path:
    """Imagens sintéticas variadas (com e sem pluma) já rotuladas em formato YOLO.

    Cada imagem pertence a um "cenário" (fundo + parâmetros); a divisão
    treino/val/teste é feita POR CENÁRIO (ver dataset.group_split), nunca por imagem.
    """
    rng = np.random.default_rng(seed)
    out_dir = Path(out_dir)
    img_dir, lab_dir = out_dir / "all" / "images", out_dir / "all" / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lab_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    n_scen = max(10, n_images // 6)
    for i in range(n_images):
        scen = int(rng.integers(0, n_scen))
        srng = np.random.default_rng(seed * 1000 + scen)
        bg = sky_background(H, W, srng, clouds=int(srng.integers(1, 5)))
        bg = bg * rng.uniform(0.6, 1.2)  # iluminação
        neg = rng.random() < neg_frac
        tau = np.zeros((H, W))
        if not neg:
            direction = 1 if rng.random() < 0.5 else -1
            su = rng.uniform(0.05, 0.4) * W if direction > 0 else rng.uniform(0.6, 0.95) * W
            sv = rng.uniform(0.35, 0.75) * H
            a, b = rng.uniform(0.3, 1.0), rng.uniform(0.6, 0.9)
            turb = cv2.GaussianBlur(rng.random((H, W)), (0, 0), 6)
            turb = 0.7 + 0.6 * (turb - turb.min()) / (np.ptp(turb) + 1e-9)
            tau = plume_tau(H, W, su, sv, a, b, rng.uniform(80, 0.8 * W), direction,
                            tau_peak=rng.uniform(2, 8), rise_px=rng.uniform(0, 60), turb=turb)
        smoke = np.array([0.35, 0.33, 0.32]) * rng.uniform(0.5, 2.2)
        img = to_bgr8(compose(bg, tau, smoke), gamma, rng, noise=rng.uniform(0.005, 0.03))
        name = f"syn_{i:05d}"
        imwrite(str(img_dir / f"{name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
        lines = []
        m = tau > 0.05
        if m.any():
            ys, xs = np.nonzero(m)
            x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
            lines.append(f"0 {(x0 + x1) / 2 / W:.6f} {(y0 + y1) / 2 / H:.6f} {(x1 - x0) / W:.6f} {(y1 - y0) / H:.6f}")
        (lab_dir / f"{name}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
        rows.append({"image": f"{name}.jpg", "group": f"cenario_{scen:03d}", "has_plume": bool(lines)})
    pd.DataFrame(rows).to_csv(out_dir / "all" / "index.csv", index=False)
    return out_dir / "all"

