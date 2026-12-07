"""Extração de quadros com carimbo de tempo (seção 5: pré-processamento).

O vídeo original nunca é alterado. Cada transformação aplicada (amostragem,
redimensionamento, formato) fica registrada em ``frames.csv`` e no run.json.
"""
from __future__ import annotations

from pathlib import Path

import cv2

from .imgio import imread, imwrite
import pandas as pd

from .metadata import VideoMeta


def video_info(path) -> dict:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Não foi possível abrir o vídeo: {path}")
    info = {
        "fps": cap.get(cv2.CAP_PROP_FPS) or 30.0,
        "n_frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    }
    info["duration_s"] = info["n_frames"] / info["fps"]
    cap.release()
    return info


def extract_frames(video_path, out_dir, meta: VideoMeta, step: int = 1,
                   max_side: int | None = None, jpg_quality: int = 95,
                   start_s: float | None = None, end_s: float | None = None) -> pd.DataFrame:
    """Extrai 1 a cada ``step`` quadros. Retorna a tabela de quadros.

    ``start_s``/``end_s`` restringem a extração a um trecho do vídeo (ex.: para excluir a
    vinheta final de um vídeo editado) sem alterar o arquivo original. O índice e o tempo
    de cada quadro continuam contados a partir do início do vídeo original.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    info = video_info(video_path)
    fps = info["fps"]
    cap = cv2.VideoCapture(str(video_path))
    rows = []
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t_rel = idx / fps
        if end_s is not None and t_rel > end_s:
            break
        if idx % step == 0 and (start_s is None or t_rel >= start_s):
            h, w = frame.shape[:2]
            scale = 1.0
            if max_side and max(h, w) > max_side:
                scale = max_side / max(h, w)
                frame = cv2.resize(frame, (round(w * scale), round(h * scale)),
                                   interpolation=cv2.INTER_AREA)
            name = f"{meta.video_id}_f{idx:06d}.jpg"
            imwrite(str(out_dir / name), frame, [cv2.IMWRITE_JPEG_QUALITY, jpg_quality])
            t_utc = meta.frame_time_utc(idx, fps)
            rows.append({
                "video_id": meta.video_id,
                "frame_idx": idx,
                "t_rel_s": round(idx / fps, 4),
                "t_utc": t_utc.isoformat() if t_utc else None,
                "file": name,
                "width": frame.shape[1],
                "height": frame.shape[0],
                "scale_from_original": round(scale, 6),
            })
        idx += 1
    cap.release()
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "frames.csv", index=False)
    return df


def load_frames_table(frames_dir) -> pd.DataFrame:
    return pd.read_csv(Path(frames_dir) / "frames.csv")
