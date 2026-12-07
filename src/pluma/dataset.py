"""Montagem do conjunto de dados YOLO e divisão treino/validação/teste (seção 4).

Regra central: quadros muito parecidos (mesmo vídeo, mesma sequência, mesmo
cenário) ficam TODOS no mesmo subconjunto. A divisão é feita sobre GRUPOS e
não sobre imagens, para não superestimar a generalização.

Fontes que podem ser combinadas:
  - D-Fire (Venâncio et al., 2022; CC0): imagens de fumaça/fogo já em formato YOLO.
    Grupo = prefixo do arquivo (aproxima a origem/vídeo de cada imagem).
  - Quadros do(s) vídeo(s) próprio(s) anotados à mão: grupo = vídeo + bloco temporal.
  - Dados sintéticos (synthetic.make_dataset): grupo = cenário.
"""
from __future__ import annotations

import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


def group_split(groups: list[str], ratios: dict, seed: int = 42) -> dict[str, str]:
    """Sorteia grupos inteiros para train/val/test aproximando as proporções."""
    uniq = sorted(set(groups))
    rng = np.random.default_rng(seed)
    rng.shuffle(uniq)
    counts = pd.Series(groups).value_counts()
    total = counts.sum()
    names = ["train", "val", "test"]
    target = {k: ratios.get(k, 0) * total for k in names}
    filled = {k: 0 for k in names}
    out = {}
    # garante ao menos um grupo em val e test quando houver grupos suficientes
    order = names[::-1] if len(uniq) >= 3 else names
    for g in uniq:
        need = {k: target[k] - filled[k] for k in names}
        pending = [k for k in order if filled[k] == 0 and target[k] > 0]
        k = pending[0] if pending else max(need, key=need.get)
        out[g] = k
        filled[k] += counts[g]
    return out


def temporal_blocks(frame_idx: np.ndarray, fps: float, block_s: float, gap_s: float) -> list:
    """Para UM vídeo: divide em blocos contíguos de ``block_s`` segundos e descarta
    quadros a menos de ``gap_s`` das fronteiras (zona de exclusão). Retorna o nome do
    bloco ou None (descartado)."""
    t = np.asarray(frame_idx) / fps
    blk = np.floor(t / block_s).astype(int)
    pos = t - blk * block_s
    keep = (pos >= gap_s / 2) & (pos <= block_s - gap_s / 2)
    return [f"bloco_{b:03d}" if k else None for b, k in zip(blk, keep)]


def build_yolo_dataset(items: pd.DataFrame, out_dir: Path, ratios: dict, seed: int = 42,
                       class_names=("pluma",), source_ratios: dict | None = None) -> dict:
    """``items``: colunas image (caminho), label (caminho .txt), group e source.
    Copia para out_dir/{images,labels}/{train,val,test} e escreve data.yaml.

    A divisão por grupos é feita SEPARADAMENTE para cada fonte. Assim, um vídeo com poucos
    blocos não fica com um teste minúsculo só porque foi sorteado junto com milhares de
    imagens do D-Fire. ``source_ratios`` permite proporções próprias para cada fonte."""
    out_dir = Path(out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    source_ratios = source_ratios or {}
    assign = {}
    srcs = items["source"] if "source" in items else pd.Series("todos", index=items.index)
    for src in sorted(srcs.unique()):
        groups = items.loc[srcs == src, "group"].tolist()
        assign.update(group_split(groups, source_ratios.get(src, ratios), seed))
    items = items.copy()
    items["split"] = items["group"].map(assign)
    for _, r in items.iterrows():
        for kind, src in (("images", r.image), ("labels", r.label)):
            dst = out_dir / kind / r.split / Path(src).name
            dst.parent.mkdir(parents=True, exist_ok=True)
            if Path(src).exists():
                shutil.copy2(src, dst)
            elif kind == "labels":
                dst.write_text("")
    data = {"path": str(out_dir.resolve().as_posix()), "train": "images/train", "val": "images/val",
            "test": "images/test", "names": {i: n for i, n in enumerate(class_names)}}
    (out_dir / "data.yaml").write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False),
                                       encoding="utf-8")
    items.to_csv(out_dir / "split.csv", index=False)
    summary = items.groupby("split").agg(images=("image", "count"), groups=("group", "nunique"))
    return {"assignment": assign, "summary": summary.to_dict()}


# ---------------------------------------------------------------- fontes
def items_from_synthetic(all_dir: Path) -> pd.DataFrame:
    idx = pd.read_csv(Path(all_dir) / "index.csv")
    return pd.DataFrame({
        "image": [str(Path(all_dir) / "images" / f) for f in idx.image],
        "label": [str(Path(all_dir) / "labels" / (Path(f).stem + ".txt")) for f in idx.image],
        "group": "syn_" + idx.group,
        "source": "sintetico",
    })


def items_from_dfire(root: Path, smoke_class: int = 0, keep_negatives: bool = True,
                     max_images: int | None = None, seed: int = 42) -> pd.DataFrame:
    """Importa o D-Fire mantendo só a classe fumaça, remapeada para 0 ("pluma").

    Confira ``smoke_class`` no arquivo de classes do dataset baixado (o README do
    D-Fire não fixa o número; nas versões YOLO usuais 0 = smoke, 1 = fire).
    Rótulos convertidos são gravados em ``<root>/_labels_pluma``.
    """
    root = Path(root)
    imgs = [p for p in root.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png")]
    if max_images and len(imgs) > max_images:
        rng = np.random.default_rng(seed)
        imgs = list(rng.choice(imgs, max_images, replace=False))
    conv = root / "_labels_pluma"
    conv.mkdir(exist_ok=True)
    rows = []
    for im in imgs:
        lab = im.parent.parent / "labels" / (im.stem + ".txt")
        lines = []
        if lab.exists():
            for line in lab.read_text().splitlines():
                p = line.split()
                if p and int(p[0]) == smoke_class:
                    lines.append("0 " + " ".join(p[1:5]))
        if not lines and not keep_negatives:
            continue
        out = conv / (im.stem + ".txt")
        out.write_text("\n".join(lines) + ("\n" if lines else ""))
        rows.append({"image": str(im), "label": str(out), "group": "dfire_" + _dfire_group(im.stem),
                     "source": "dfire"})
    return pd.DataFrame(rows)


def _dfire_group(stem: str) -> str:
    # ex.: "AoF06723" -> "AoF"; "PublicDataset00123" -> "PublicDataset"; "WEB09440" -> "WEB"
    m = re.match(r"([A-Za-z_]+)", stem)
    base = m.group(1) if m else "x"
    num = re.findall(r"\d+", stem)
    # blocos de 200 números consecutivos ~ mesma sequência de origem
    blk = int(num[0]) // 200 if num else 0
    return f"{base}_{blk:04d}"


def items_from_annotated_video(frames_dir: Path, labels_dir: Path, frames: pd.DataFrame,
                               fps: float, block_s: float, gap_s: float, video_id: str) -> pd.DataFrame:
    """Quadros anotados à mão de um vídeo próprio, agrupados em blocos temporais."""
    blocks = temporal_blocks(frames.frame_idx.values, fps, block_s, gap_s)
    rows = []
    for (_, fr), blk in zip(frames.iterrows(), blocks):
        lab = Path(labels_dir) / (Path(fr.file).stem + ".txt")
        if blk is None or not lab.exists():
            continue
        rows.append({"image": str(Path(frames_dir) / fr.file), "label": str(lab),
                     "group": f"{video_id}_{blk}", "source": video_id})
    return pd.DataFrame(rows)
