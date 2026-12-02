"""Profundidade óptica pela Lei de Beer-Lambert e ajuste do perfil gaussiano.

Lei de Beer-Lambert:   I = I0 · exp(-τ),   τ = k ∫ c dl
  I   intensidade observada através da pluma (linearizada)
  I0  intensidade do fundo sem pluma (estimada por inpainting da região mascarada)
  τ   profundidade óptica = concentração integrada ao longo da linha de visada

Ligação com o modelo de pluma gaussiana: integrando
  C(x,y,z) = Q / (2π U σy σz) · exp(-y²/2σy²) · exp(-(z-H)²/2σz²)
ao longo da linha de visada (y, câmera de lado) obtém-se
  τ(x,z) ∝ Q / (√(2π) U σz(x)) · exp(-(z-H)²/2σz(x)²)
Logo, num corte transversal à distância x da fonte, o perfil de τ é gaussiano
com desvio-padrão σz(x), e a área sob o perfil, ∫τ dz ∝ Q/U, é constante em x
(conservação de massa). Ajustamos σ(x) = a·x^b (forma usada nas curvas de
Pasquill-Gifford) às larguras medidas.

Limitações: τ é RELATIVO (k desconhecido); a câmera aplica gamma (linearizamos);
fumaça clara espalha luz e pode ficar mais brilhante que o fundo (τ < 0: o
módulo |τ| é usado como contraste óptico); fundo não uniforme gera erro em I0.
"""
from __future__ import annotations

import math

import cv2
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import curve_fit

from .features import mask_features


def linear_luminance(img_bgr: np.ndarray, gamma: float = 2.2) -> np.ndarray:
    x = img_bgr.astype(np.float32) / 255.0
    x = np.power(np.clip(x, 0, 1), gamma)
    b, g, r = x[..., 0], x[..., 1], x[..., 2]
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def estimate_background(lum: np.ndarray, mask: np.ndarray, radius: int = 15,
                        method: str = "poly", degree: int = 2, work_side: int = 320) -> np.ndarray:
    """I0: luminância do fundo sob a pluma.

    poly     superfície polinomial de grau ``degree`` em (u, v) ajustada por mínimos
             quadrados aos pixels de um ANEL em volta da máscara (largura ~ ``radius``
             vezes 4). Adequado a fundos suaves (céu).
    inpaint  inpainting de Telea em escala reduzida (fundos com textura); o resultado
             é limitado ao intervalo de valores do anel para evitar extrapolação.
    """
    H, W = lum.shape
    m8 = mask.astype(np.uint8)
    inner = cv2.dilate(m8, np.ones((5, 5), np.uint8))
    k = max(5, 4 * radius) | 1
    ring = (cv2.dilate(m8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0) & (inner == 0)
    if ring.sum() < 50:
        ring = inner == 0
    lo, hi = np.percentile(lum[ring], 1), np.percentile(lum[ring], 99)
    bg = lum.copy()
    region = inner > 0
    if method == "poly":
        ys, xs = np.nonzero(ring)
        if ys.size > 20000:
            sel = np.random.default_rng(0).choice(ys.size, 20000, replace=False)
            ys, xs = ys[sel], xs[sel]
        A = _poly_terms(xs / W, ys / H, degree)
        coef, *_ = np.linalg.lstsq(A, lum[ys, xs], rcond=None)
        ry, rx = np.nonzero(region)
        bg[ry, rx] = _poly_terms(rx / W, ry / H, degree) @ coef
    else:
        s = min(1.0, work_side / max(H, W))
        small = cv2.resize(lum, (max(1, int(W * s)), max(1, int(H * s))), interpolation=cv2.INTER_AREA)
        m = cv2.resize(inner, (small.shape[1], small.shape[0]), interpolation=cv2.INTER_NEAREST)
        filled = cv2.inpaint(small.astype(np.float32), m, max(3, int(radius * s)), cv2.INPAINT_TELEA)
        up = cv2.resize(filled, (W, H), interpolation=cv2.INTER_LINEAR)
        bg[region] = up[region]
    bg[region] = np.clip(bg[region], lo, hi)
    return bg


def _poly_terms(x, y, degree):
    return np.stack([x ** i * y ** j for i in range(degree + 1) for j in range(degree + 1 - i)], axis=1)


def estimate_path_radiance(I: np.ndarray, I0: np.ndarray, mask: np.ndarray, pct: float = 0.5) -> float:
    """Radiância própria da fumaça S (luz espalhada pela própria pluma).

    Modelo com absorção + espalhamento:  I = I0·e^{-τ} + S·(1 - e^{-τ}).
    Quando τ → ∞, I → S; então S é estimado pelo valor extremo de I dentro da
    máscara, do lado oposto ao fundo (mínimo se a fumaça escurece a cena, máximo se
    a clareia). Só é confiável se parte da pluma for quase opaca (perto da fonte).
    """
    inside = mask > 0
    if not inside.any():
        return 0.0
    darker = np.median(I[inside]) <= np.median(I0[inside])
    v = np.percentile(I[inside], pct if darker else 100 - pct)
    return float(v * 0.97 if darker else v * 1.03)


def optical_depth(img_bgr: np.ndarray, mask: np.ndarray, gamma: float = 2.2,
                  radius: int = 15, method: str = "poly",
                  path_radiance: str | float = "auto") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Retorna (tau, I, I0). Fora da máscara tau = 0.

    ``path_radiance``:
      0       Beer-Lambert puro, τ = -ln(I/I0) (só absorção). Satura no núcleo
              opaco quando a fumaça tem brilho próprio.
      "auto"  τ = -ln((I - S)/(I0 - S)) com S estimado (estimate_path_radiance).
      número  S informado.
    """
    I = linear_luminance(img_bgr, gamma)
    I0 = estimate_background(I, mask, radius, method)
    eps = 1e-4
    S = estimate_path_radiance(I, I0, mask) if path_radiance == "auto" else float(path_radiance)
    num, den = I - S, I0 - S
    ratio = np.where(np.sign(num) == np.sign(den), (np.abs(num) + eps) / (np.abs(den) + eps), eps)
    tau = -np.log(np.clip(ratio, eps, None))
    tau[mask == 0] = 0.0
    optical_depth.last_S = S
    return tau.astype(np.float32), I, I0


def gaussian(s, A, s0, sigma, b):
    return A * np.exp(-0.5 * ((s - s0) / sigma) ** 2) + b


def _gauss0(s, A, s0, sigma):
    return A * np.exp(-0.5 * ((s - s0) / sigma) ** 2)


def fit_profile(s: np.ndarray, y: np.ndarray, valid: np.ndarray | None = None) -> dict | None:
    """Ajusta A·exp(-(s-s0)²/2σ²) ao perfil.

    Se ``valid`` for dado, só as amostras DENTRO da máscara entram no ajuste.
    Isso importa: a máscara corta as caudas da gaussiana e tratar o lado de fora
    como τ = 0 subestima σ (mais onde a pluma é tênue, enviesando o expoente b).
    Como o fundo já foi removido (τ = 0 longe da pluma), não há termo constante.
    A área sob o perfil é calculada pela gaussiana ajustada (A·σ·√(2π)), que
    inclui as caudas cortadas.
    """
    ok = np.isfinite(y) if valid is None else (np.isfinite(y) & valid)
    s, y = s[ok], y[ok]
    if y.size < 8 or np.nanmax(y) <= 0:
        return None
    A0 = float(y.max())
    s0 = float(s[np.argmax(y)])
    w = y.clip(min=0)
    sig0 = float(np.sqrt(np.sum(w * (s - s0) ** 2) / w.sum())) if w.sum() > 0 else (np.ptp(s) / 6)
    try:
        p, _ = curve_fit(_gauss0, s, y, p0=[A0, s0, max(sig0, 1.0)],
                         bounds=([0, s.min(), 0.5], [np.inf, s.max(), 3 * np.ptp(s) + 1]),
                         maxfev=5000)
    except (RuntimeError, ValueError):
        return None
    pred = _gauss0(s, *p)
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2)) or 1e-12
    return {"A": p[0], "s0": p[1], "sigma_px": abs(p[2]), "r2": 1 - ss_res / ss_tot,
            "integral": float(p[0] * abs(p[2]) * math.sqrt(2 * math.pi)), "n_samples": int(y.size)}


def transverse_profiles(tau: np.ndarray, mask: np.ndarray, n_profiles: int = 12,
                        half_width_frac: float = 0.6, source_end: str = "auto",
                        tau_sat: float | None = None) -> list[dict]:
    """Cortes perpendiculares ao eixo principal da pluma, ajustando uma gaussiana a cada um.

    x = distância ao longo do eixo (px) a partir da extremidade considerada fonte.
    ``tau_sat``: amostras com τ acima disso são excluídas do ajuste (núcleo saturado:
    a câmera não distingue "opaco" de "muito opaco", o que achata o topo do perfil).
    """
    f = mask_features(mask)
    if f is None:
        return []
    cx, cy = f["centroid_u"], f["centroid_v"]
    ang = math.radians(f["orientation_deg"])
    ax = np.array([math.cos(ang), -math.sin(ang)])  # eixo em coords de imagem (v para baixo)
    pe = np.array([-ax[1], ax[0]])                    # perpendicular
    ys, xs = np.nonzero(mask)
    proj = (xs - cx) * ax[0] + (ys - cy) * ax[1]
    perp = (xs - cx) * pe[0] + (ys - cy) * pe[1]
    lo, hi = np.percentile(proj, 2), np.percentile(proj, 98)
    x_lo, x_hi = np.percentile(proj, 0.1), np.percentile(proj, 99.9)  # pontas da máscara (origem de x)
    half = max(10.0, half_width_frac * (np.percentile(perp, 99) - np.percentile(perp, 1)))
    if source_end == "auto":
        # fonte = extremidade mais estreita da máscara
        w_lo = np.ptp(perp[proj < lo + 0.15 * (hi - lo)]) if np.any(proj < lo + 0.15 * (hi - lo)) else 0
        w_hi = np.ptp(perp[proj > hi - 0.15 * (hi - lo)]) if np.any(proj > hi - 0.15 * (hi - lo)) else 0
        start_at_lo = w_lo <= w_hi
    else:
        start_at_lo = source_end == "first"
    out = []
    positions = np.linspace(lo, hi, n_profiles + 2)[1:-1]
    s = np.linspace(-half, half, int(2 * half) + 1)
    for p in positions:
        px = cx + p * ax[0] + s * pe[0]
        py = cy + p * ax[1] + s * pe[1]
        prof = map_coordinates(tau, [py, px], order=1, mode="constant", cval=0.0)
        inside = map_coordinates(mask.astype(np.float32), [py, px], order=0, mode="constant", cval=0) > 0
        valid = inside if tau_sat is None else inside & (prof < tau_sat)
        fit = fit_profile(s, prof, valid)
        x_src = (p - x_lo) if start_at_lo else (x_hi - p)
        rec = {"x_px": float(x_src), "u": float(cx + p * ax[0]), "v": float(cy + p * ax[1]),
               "tau_max": float(prof.max()), "tau_integral_obs": float(np.trapezoid(prof.clip(min=0), s)),
               "width_in_mask_px": float(inside.sum() * (s[1] - s[0]))}
        rec["tau_integral"] = fit["integral"] if fit else np.nan
        if fit:
            rec.update({f"fit_{k}": v for k, v in fit.items()})
        out.append(rec)
    return out


def fit_power_law(x: np.ndarray, sigma: np.ndarray) -> dict | None:
    """Ajuste σ = a·x^b em escala log-log (só pontos válidos e x > 0)."""
    ok = np.isfinite(x) & np.isfinite(sigma) & (x > 0) & (sigma > 0)
    if ok.sum() < 3:
        return None
    x, sigma = x[ok], sigma[ok]
    b, loga = np.polyfit(np.log(x), np.log(sigma), 1)
    # rejeição robusta: remove perfis com resíduo log > 3 MAD (ajustes que falharam) e reajusta
    r = np.log(sigma) - (loga + b * np.log(x))
    mad = 1.4826 * np.median(np.abs(r - np.median(r))) or 1e-9
    keep = np.abs(r - np.median(r)) <= 3 * mad
    n_out = int((~keep).sum())
    if keep.sum() >= 3 and n_out:
        x, sigma = x[keep], sigma[keep]
        b, loga = np.polyfit(np.log(x), np.log(sigma), 1)
    pred = loga + b * np.log(x)
    res = np.log(sigma) - pred
    r2 = 1 - np.sum(res ** 2) / max(np.sum((np.log(sigma) - np.log(sigma).mean()) ** 2), 1e-12)
    out = {"a": float(math.exp(loga)), "b": float(b), "r2_loglog": float(r2), "n": int(x.size),
           "outliers_removed": n_out}
    # origem virtual: σ = a·(x + x0)^b. A máscara não começa exatamente na fonte
    # (a pluma pode sair do quadro ou ser tênue demais perto da fonte).
    if ok.sum() >= 5:
        try:
            p, _ = curve_fit(lambda xx, a, b, x0: a * np.power(xx + x0, b), x, sigma,
                             p0=[out["a"], out["b"], 1.0],
                             bounds=([1e-6, 0.05, -x.min() + 0.5], [np.inf, 3.0, 2 * x.max()]), maxfev=20000)
            # descarta soluções degeneradas (parâmetros presos nos limites)
            if 1e-4 < p[0] and 0.06 < p[1] < 2.9 and p[2] < 1.5 * x.max():
                out.update({"a_vo": float(p[0]), "b_vo": float(p[1]), "x0_vo_px": float(p[2])})
        except (RuntimeError, ValueError):
            pass
    return out
