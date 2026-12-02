"""Leitura/gravação de imagens compatível com caminhos Unicode no Windows.

``cv2.imread``/``cv2.imwrite`` falham silenciosamente com acentos no caminho
(ex.: "Área de Trabalho"); aqui os bytes passam por numpy.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def imread(path, flags: int = cv2.IMREAD_COLOR):
    p = Path(path)
    if not p.exists():
        return None
    return cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), flags)


def imwrite(path, img, params=None) -> bool:
    p = Path(path)
    ok, buf = cv2.imencode(p.suffix or ".png", img, params or [])
    if ok:
        buf.tofile(str(p))
    return bool(ok)
