"""Estimativa do movimento da câmera entre quadros (vídeo filmado com a mão).

Sem compensação, o deslocamento aparente do centroide mistura o movimento da
pluma com o movimento da câmera. Estimamos uma transformação de similaridade
(rotação + escala + translação) entre quadros consecutivos usando pontos ORB
do FUNDO (a região da pluma é excluída, pois ela se move de verdade) e RANSAC.

    deslocamento compensado = c_{t+1} - M_t(c_t)

onde M_t leva coordenadas do quadro t para o quadro t+1.
"""
from __future__ import annotations

import cv2
import numpy as np

_orb = None


def _detector():
    global _orb
    if _orb is None:
        _orb = cv2.ORB_create(nfeatures=2000)
    return _orb


def estimate_motion(img_a: np.ndarray, img_b: np.ndarray,
                    exclude_a: np.ndarray | None = None,
                    exclude_b: np.ndarray | None = None) -> tuple[np.ndarray, dict]:
    """Retorna (M 2x3, info). M = identidade se a estimativa falhar."""
    ga = cv2.cvtColor(img_a, cv2.COLOR_BGR2GRAY) if img_a.ndim == 3 else img_a
    gb = cv2.cvtColor(img_b, cv2.COLOR_BGR2GRAY) if img_b.ndim == 3 else img_b
    ma = _background_mask(ga.shape, exclude_a)
    mb = _background_mask(gb.shape, exclude_b)
    orb = _detector()
    ka, da = orb.detectAndCompute(ga, ma)
    kb, db = orb.detectAndCompute(gb, mb)
    if da is None or db is None or len(ka) < 10 or len(kb) < 10:
        return _phase_fallback(ga, gb, ma, mb, "poucos pontos ORB")
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = sorted(matcher.match(da, db), key=lambda m: m.distance)[:500]
    if len(matches) < 10:
        return _phase_fallback(ga, gb, ma, mb, "poucas correspondências")
    pa = np.float32([ka[m.queryIdx].pt for m in matches])
    pb = np.float32([kb[m.trainIdx].pt for m in matches])
    M, inl = cv2.estimateAffinePartial2D(pa, pb, method=cv2.RANSAC, ransacReprojThreshold=3.0)
    if M is None or int(inl.sum()) < 15:
        return _phase_fallback(ga, gb, ma, mb, "RANSAC com poucos inliers")
    n_in = int(inl.sum())
    return M, {
        "ok": True, "method": "orb", "inliers": n_in, "matches": len(matches),
        "dx": float(M[0, 2]), "dy": float(M[1, 2]),
        "rot_deg": float(np.degrees(np.arctan2(M[1, 0], M[0, 0]))),
        "scale": float(np.hypot(M[0, 0], M[1, 0])),
    }


def _phase_fallback(ga, gb, ma, mb, reason):
    """Translação pura por correlação de fase (funciona em fundos lisos, como céu,
    onde quase não há pontos ORB). A pluma é substituída pela média do fundo."""
    ident = np.array([[1, 0, 0], [0, 1, 0]], dtype=float)
    # gradientes da imagem, com a região da pluma zerada por uma máscara SUAVE
    # (bordas duras na máscara criariam arestas artificiais que acompanham a pluma)
    m = cv2.GaussianBlur(((ma > 0) & (mb > 0)).astype(np.float32), (0, 0), 8)

    def grad(g):
        g = cv2.GaussianBlur(g.astype(np.float32), (0, 0), 1.5)
        return np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))

    a, b = grad(ga) * m, grad(gb) * m
    win = cv2.createHanningWindow(a.shape[::-1], cv2.CV_32F)
    (dx, dy), resp = cv2.phaseCorrelate(a, b, win)
    ok = resp > 0.05 and abs(dx) < a.shape[1] / 8 and abs(dy) < a.shape[0] / 8
    M = np.array([[1, 0, dx], [0, 1, dy]], dtype=float) if ok else ident
    return M, {"ok": bool(ok), "method": "fase", "inliers": 0, "response": float(resp),
               "dx": float(M[0, 2]), "dy": float(M[1, 2]), "rot_deg": 0.0, "scale": 1.0,
               "reason": reason}


def apply(M: np.ndarray, u: float, v: float) -> tuple[float, float]:
    p = M @ np.array([u, v, 1.0])
    return float(p[0]), float(p[1])


def _background_mask(shape, exclude):
    m = np.full(shape[:2], 255, np.uint8)
    if exclude is not None:
        ex = cv2.dilate((exclude > 0).astype(np.uint8), np.ones((51, 51), np.uint8))
        m[ex > 0] = 0
    return m
