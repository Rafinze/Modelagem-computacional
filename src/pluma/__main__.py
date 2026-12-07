"""Linha de comando:  python -m pluma <comando> [--config configs/default.yaml]

Comandos
  synthetic       gera vídeo sintético de verificação + dataset sintético rotulado
  dataset         monta o dataset YOLO com divisão agrupada (sintético / D-Fire / anotações)
  train           treina o YOLO e avalia no conjunto de teste
  pre-annotate    pré-anota quadros com YOLOE (zero-shot) (para revisão manual)
  extract | detect | segment | track | era5 | beer-lambert | superres | evaluate
  run             executa extract -> detect -> segment -> track -> era5 -> beer-lambert -> evaluate
  report          gera outputs/<video>/relatorio.md
"""
from __future__ import annotations

import argparse
import sys

from .config import load_config, resolve


def main(argv=None):
    ap = argparse.ArgumentParser(prog="pluma", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--imgsz", type=int)
    ap.add_argument("--n-images", type=int, default=300)
    ap.add_argument("--dfire", help="pasta do D-Fire baixado (opcional, para o comando dataset)")
    ap.add_argument("--dfire-max", type=int, default=3000)
    ap.add_argument("--smoke-class", type=int, default=0)
    ap.add_argument("--no-synthetic", action="store_true", help="dataset sem imagens sintéticas")
    ap.add_argument("--skip", nargs="*", default=[], help="etapas a pular no comando run")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    cmd = a.command

    if cmd == "synthetic":
        from .synthetic import make_dataset, make_video

        truth = make_video(resolve("data/synthetic"), seed=cfg["seed"])
        print("[synthetic] vídeo:", resolve("data/synthetic/synthetic.mp4"), truth)
        d = make_dataset(resolve("data/synthetic/dataset"), n_images=a.n_images, seed=cfg["seed"])
        print("[synthetic] dataset:", d)
    elif cmd == "dataset":
        _dataset(cfg, a)
    elif cmd == "train":
        from .train import train

        train(cfg, epochs=a.epochs, imgsz=a.imgsz)
    elif cmd == "pre-annotate":
        _pre_annotate(cfg)
    elif cmd == "run":
        from .pipeline import ORDER, STEPS

        for s in ORDER:
            if s not in a.skip:
                STEPS[s](cfg)
        from .report import write_report

        print("[report]", write_report(cfg))
    elif cmd == "report":
        from .report import write_report

        print("[report]", write_report(cfg))
    else:
        from .pipeline import STEPS

        if cmd not in STEPS:
            ap.error(f"comando desconhecido: {cmd}")
        STEPS[cmd](cfg)


def _dataset(cfg, a):
    import pandas as pd

    from . import dataset as ds
    from .explog import Run

    parts = []
    if not a.no_synthetic and resolve("data/synthetic/dataset/all/index.csv").exists():
        parts.append(ds.items_from_synthetic(resolve("data/synthetic/dataset/all")))
    if a.dfire:
        parts.append(ds.items_from_dfire(resolve(a.dfire), a.smoke_class, max_images=a.dfire_max, seed=cfg["seed"]))
    # anotações manuais de vídeos próprios: data/annotations/<video_id>/labels
    from .frames import video_info
    from .metadata import VideoMeta

    for ann in sorted(resolve("data/annotations").glob("*/labels")):
        vid = ann.parent.name
        fdir = resolve(cfg["paths"]["frames"]) / vid
        if (fdir / "frames.csv").exists():
            frames = pd.read_csv(fdir / "frames.csv")
            meta = VideoMeta.load(cfg["video"]["metadata"])
            fps = video_info(resolve(cfg["video"]["path"]))["fps"] if meta.video_id == vid else 30.0
            parts.append(ds.items_from_annotated_video(fdir, ann, frames, fps, cfg["split"]["block_seconds"],
                                                       cfg["split"]["gap_seconds"], vid))
    parts = [p for p in parts if not p.empty]
    if not parts:
        sys.exit("Nenhuma fonte de dados. Rode `python -m pluma synthetic`, passe --dfire ou anote quadros.")
    items = pd.concat(parts, ignore_index=True)
    out = resolve(cfg["train"]["data_yaml"]).parent
    with Run(cfg, "dataset", {"sources": items.source.value_counts().to_dict(), "ratios": cfg["split"]["ratios"]}) as run:
        vr = cfg["split"].get("video_ratios")
        src_r = {v: vr for v in items.source.unique() if v not in ("dfire", "sintetico")} if vr else None
        info = ds.build_yolo_dataset(items, out, cfg["split"]["ratios"], cfg["seed"], source_ratios=src_r)
        run.log_metric(**{f"{k}_{s}": v for k, d in info["summary"].items() for s, v in d.items()})
        print("[dataset]", out, info["summary"])


def _pre_annotate(cfg):
    """YOLOE ("smoke") -> rótulos YOLO em data/annotations/<video>/labels_pre/.
    Revise/corrija no CVAT, Label Studio ou Roboflow e salve em .../labels/."""
    from .imgio import imread

    from .detect import detect_image, load_detector, write_yolo_labels
    from .frames import load_frames_table
    from .metadata import VideoMeta

    c = {**cfg, "detector": {**cfg["detector"], "backend": "yoloe", "conf": 0.05}}
    meta = VideoMeta.load(cfg["video"]["metadata"])
    fdir = resolve(cfg["paths"]["frames"]) / meta.video_id
    frames = load_frames_table(fdir)
    model = load_detector(c)
    out = resolve("data/annotations") / meta.video_id / "labels_pre"
    n = 0
    for _, fr in frames.iterrows():
        img = imread(str(fdir / fr.file))
        dets = detect_image(model, img, c)
        write_yolo_labels(out / (fr.file.rsplit(".", 1)[0] + ".txt"), dets, img.shape[1], img.shape[0])
        n += bool(dets)
    print(f"[pre-annotate] {n}/{len(frames)} quadros com caixas -> {out}")


if __name__ == "__main__":
    main()
