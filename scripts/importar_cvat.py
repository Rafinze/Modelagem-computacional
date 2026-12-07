"""Importa as anotações exportadas do CVAT para data/annotations/<video>/.

Uso:
  python scripts/importar_cvat.py --caixas  "<export YOLO 1.1>.zip"
  python scripts/importar_cvat.py --mascaras "<export CVAT for images 1.1>.zip"
  (as duas opções podem ir juntas; --video padrão = video01)

Caixas   -> data/annotations/<video>/labels/<quadro>.txt (classe 0 = pluma; .txt vazio = sem pluma)
Máscaras -> data/annotations/<video>/masks/<quadro>.png  (255 = pluma, 0 = fundo; só quadros com polígono)

As máscaras vêm dos POLÍGONOS do export "CVAT for images 1.1" (annotations.xml). O export
"Segmentation mask 1.1" não serve quando o quadro tem caixa e polígono: o CVAT pinta a caixa
por cima do polígono, e o contorno se perde.

Confere se cada quadro existe em data/interim/frames/<video>/ e se a máscara tem o mesmo tamanho.
"""
from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pluma.config import resolve  # noqa: E402
from pluma.imgio import imread, imwrite  # noqa: E402


def _iou_xywh(a, b) -> float:
    ax0, ay0, ax1, ay1 = a[0] - a[2] / 2, a[1] - a[3] / 2, a[0] + a[2] / 2, a[1] + a[3] / 2
    bx0, by0, bx1, by1 = b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2
    iw, ih = max(0.0, min(ax1, bx1) - max(ax0, bx0)), max(0.0, min(ay1, by1) - max(ay0, by0))
    inter = iw * ih
    return inter / (a[2] * a[3] + b[2] * b[3] - inter + 1e-12)


def importar_caixas(zpath: Path, frames: Path, dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    n = n_caixas = vazios = 0
    with zipfile.ZipFile(zpath) as z:
        txts = [m for m in z.namelist() if m.endswith(".txt") and "/obj_" in "/" + m and Path(m).stem.startswith("video")]
        if not txts:
            sys.exit(f"Nenhum .txt de quadro em {zpath}. O export é 'YOLO 1.1'?")
        for m in txts:
            stem = Path(m).stem
            if not (frames / f"{stem}.jpg").exists():
                print(f"  [aviso] {stem}: quadro não existe em {frames}, ignorado")
                continue
            linhas, caixas = [], []
            for ln in z.read(m).decode("utf-8").splitlines():
                p = ln.split()
                if len(p) >= 5:
                    if p[0] != "0":
                        sys.exit(f"{m}: classe {p[0]} != 0. Use um único rótulo 'pluma' no CVAT.")
                    b = [float(v) for v in p[1:5]]
                    if any(_iou_xywh(b, c) > 0.8 for c in caixas):
                        continue  # duplicata (ex.: caixa derivada do polígono)
                    caixas.append(b)
                    linhas.append(" ".join(p[:5]))
            (dst / f"{stem}.txt").write_text("\n".join(linhas) + ("\n" if linhas else ""), encoding="utf-8")
            n += 1
            n_caixas += len(linhas)
            vazios += not linhas
    print(f"[caixas] {n} quadros, {n_caixas} caixas ({vazios} quadros sem pluma) -> {dst}")


def importar_mascaras(zpath: Path, frames: Path, dst: Path) -> None:
    import xml.etree.ElementTree as ET

    import cv2

    dst.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zpath) as z:
        xmls = [m for m in z.namelist() if m.endswith("annotations.xml")]
        if not xmls:
            sys.exit(f"Nenhum annotations.xml em {zpath}. Exporte no formato 'CVAT for images 1.1'.")
        root = ET.fromstring(z.read(xmls[0]))
    n = 0
    for im in root.iter("image"):
        polys = [pg for pg in im.findall("polygon") if pg.get("label") == "pluma"]
        if not polys:
            continue
        stem = Path(im.get("name")).stem
        fr = frames / f"{stem}.jpg"
        if not fr.exists():
            print(f"  [aviso] {stem}: quadro não existe, ignorado")
            continue
        h, w = imread(fr).shape[:2]
        if (int(im.get("height")), int(im.get("width"))) != (h, w):
            sys.exit(f"{stem}: tamanho no CVAT {im.get('width')}x{im.get('height')} != quadro {w}x{h}")
        mask = np.zeros((h, w), np.uint8)
        for pg in polys:
            pts = np.array([[float(v) for v in xy.split(",")] for xy in pg.get("points").split(";")])
            cv2.fillPoly(mask, [np.round(pts).astype(np.int32)], 255)
        imwrite(str(dst / f"{stem}.png"), mask)
        n += 1
        print(f"  {stem}: {len(polys)} polígono(s), {100 * (mask > 0).mean():.1f}% do quadro")
    print(f"[máscaras] {n} máscaras -> {dst}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--caixas", type=Path)
    ap.add_argument("--mascaras", type=Path)
    ap.add_argument("--video", default="video01")
    a = ap.parse_args()
    if not (a.caixas or a.mascaras):
        ap.error("informe --caixas e/ou --mascaras")
    frames = resolve(f"data/interim/frames/{a.video}")
    ann = resolve(f"data/annotations/{a.video}")
    if a.caixas:
        importar_caixas(a.caixas, frames, ann / "labels")
    if a.mascaras:
        importar_mascaras(a.mascaras, frames, ann / "masks")


if __name__ == "__main__":
    main()
