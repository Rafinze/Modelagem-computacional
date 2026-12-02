"""Super-resolução (seção 5 do guia).

Modelo: Real-ESRGAN "realesr-general-x4v3" (SRVGGNet compacto, x4), carregado
com a biblioteca ``spandrel``. Linha de base: interpolação bicúbica.

Desenho do experimento (pipeline.superres_step):
  1. quadro original (referência, resolução cheia) -> detecção + máscara de referência
  2. reduz por ``downscale`` (simula câmera de baixa resolução / pluma distante)
  3. recupera o tamanho original por (a) bicúbica e (b) Real-ESRGAN
  4. roda detecção e segmentação nas duas versões e compara com a referência
     (IoU da caixa e da máscara, diferença de área e centroide)
As imagens originais e ampliadas ficam vinculadas pelo mesmo nome de arquivo.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

WEIGHT_URLS = {
    "realesr-general-x4v3":
        "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth",
}


def download_weights(name: str, dest: Path) -> Path:
    import requests

    dest = Path(dest)
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    r = requests.get(WEIGHT_URLS[name], timeout=120)
    r.raise_for_status()
    dest.write_bytes(r.content)
    return dest


class SuperResolver:
    def __init__(self, weights: Path, device: str = "cpu"):
        import torch
        from spandrel import ModelLoader

        self.torch = torch
        self.model = ModelLoader().load_from_file(str(weights)).to(device).eval()
        self.scale = self.model.scale
        self.device = device

    def __call__(self, img_bgr: np.ndarray, tile: int = 256) -> np.ndarray:
        torch = self.torch
        rgb = img_bgr[..., ::-1].astype(np.float32) / 255.0
        H, W = rgb.shape[:2]
        out = np.zeros((H * self.scale, W * self.scale, 3), np.float32)
        with torch.no_grad():
            for y in range(0, H, tile):
                for x in range(0, W, tile):
                    pad = 8
                    y0, x0 = max(0, y - pad), max(0, x - pad)
                    y1, x1 = min(H, y + tile + pad), min(W, x + tile + pad)
                    t = torch.from_numpy(np.ascontiguousarray(rgb[y0:y1, x0:x1].transpose(2, 0, 1)))[None]
                    o = self.model(t.to(self.device))[0].cpu().numpy().transpose(1, 2, 0)
                    s = self.scale
                    oy, ox = (y - y0) * s, (x - x0) * s
                    hh, ww = min(tile, H - y) * s, min(tile, W - x) * s
                    out[y * s:y * s + hh, x * s:x * s + ww] = o[oy:oy + hh, ox:ox + ww]
        return (np.clip(out, 0, 1)[..., ::-1] * 255).astype(np.uint8)


def degrade(img: np.ndarray, factor: int) -> np.ndarray:
    H, W = img.shape[:2]
    return cv2.resize(img, (W // factor, H // factor), interpolation=cv2.INTER_AREA)


def bicubic_up(img_small: np.ndarray, size_wh: tuple[int, int]) -> np.ndarray:
    return cv2.resize(img_small, size_wh, interpolation=cv2.INTER_CUBIC)


def match_size(img: np.ndarray, size_wh: tuple[int, int]) -> np.ndarray:
    if (img.shape[1], img.shape[0]) == tuple(size_wh):
        return img
    return cv2.resize(img, size_wh, interpolation=cv2.INTER_AREA)
