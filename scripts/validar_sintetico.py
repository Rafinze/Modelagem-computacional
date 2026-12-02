"""Validação dos métodos com o gabarito sintético (separa as fontes de erro).

Uso:  python scripts/validar_sintetico.py

Gera em outputs/synthetic/:
  validacao_segmentadores.csv   IoU de SAM e GrabCut contra a máscara verdadeira,
                                usando as caixas do YOLO e as caixas verdadeiras
  validacao_beer_lambert.csv    expoente b de σ(x) = a·x^b em 4 cenários:
        tau_verdadeiro + mascara_verdadeira   (só o ajuste de perfis)
        tau_imagem     + mascara_verdadeira   (efeito da inversão de Beer-Lambert)
        tau_imagem     + mascara_SAM          (pipeline completo)
     e variantes de inversão (pura × com radiância própria; com e sem exclusão do núcleo saturado)
  validacao_tau_por_faixa.csv   τ estimado × τ verdadeiro por faixa de τ
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pluma import beer_lambert as bl  # noqa: E402
from pluma.config import load_config, resolve  # noqa: E402
from pluma.evaluate import seg_metrics  # noqa: E402
from pluma.features import mask_features  # noqa: E402
from pluma.imgio import imread  # noqa: E402
from pluma.segment import segment_boxes  # noqa: E402

cfg = load_config("configs/synthetic.yaml")
frames_dir = resolve("data/interim/frames/synthetic")
gt_dir = resolve("data/synthetic/gt_masks")
out = resolve("outputs/synthetic")
truth = yaml.safe_load(resolve("data/synthetic/ground_truth.yaml").read_text(encoding="utf-8"))
det = pd.read_csv(out / "detections.csv")
stems = sorted(p.stem for p in frames_dir.glob("*.jpg"))[::6]


def load(stem):
    img = imread(frames_dir / f"{stem}.jpg")
    gt = (imread(gt_dir / f"{stem}.png", 0) > 127).astype(np.uint8)
    tau_true = np.load(gt_dir / f"{stem}_tau.npy").astype(np.float32)
    return img, gt, tau_true


# ------------------------------------------------------------ segmentadores
rows = []
for stem in stems:
    img, gt, _ = load(stem)
    fidx = int(stem.split("_f")[1])
    d = det[det.frame_idx == fidx].sort_values("conf", ascending=False)
    f = mask_features(gt)
    gt_box = {"x0": f["bbox_x0"], "y0": f["bbox_y0"], "x1": f["bbox_x1"], "y1": f["bbox_y1"], "conf": 1.0}
    boxes = {"caixa_verdadeira": gt_box}
    if len(d):
        boxes["caixa_yolo"] = d.iloc[0][["x0", "y0", "x1", "y1", "conf"]].to_dict()
    for seg in ("sam", "grabcut"):
        c = {**cfg, "segmenter": {**cfg["segmenter"], "backend": seg}}
        for bname, b in boxes.items():
            m = segment_boxes(img, [b], c)[0]
            rows.append({"frame": stem, "segmentador": seg, "caixa": bname, **seg_metrics(m, gt)})
seg = pd.DataFrame(rows)
seg.to_csv(out / "validacao_segmentadores.csv", index=False)
print(seg.groupby(["segmentador", "caixa"])[["iou", "dice", "area_ratio"]].mean().round(3))

# ------------------------------------------------------------- Beer-Lambert
cases = {
    "tau_verdadeiro | mascara_verdadeira": dict(tau="true", mask="gt", pr=0, sat=None),
    "tau_imagem (puro) | mascara_verdadeira": dict(tau="img", mask="gt", pr=0, sat=None),
    "tau_imagem (radiância S) | mascara_verdadeira": dict(tau="img", mask="gt", pr="auto", sat=None),
    "tau_imagem (S, sem núcleo saturado) | mascara_verdadeira": dict(tau="img", mask="gt", pr="auto", sat=1.5),
    "tau_imagem (S, sem núcleo saturado) | mascara_SAM": dict(tau="img", mask="sam", pr="auto", sat=1.5),
}
res, bins_rows = [], []
for name, cs in cases.items():
    prof = []
    for stem in stems:
        img, gt, tau_true = load(stem)
        if cs["mask"] == "gt":
            m = gt
        else:
            mp = out / "masks" / f"{stem}_d0.png"
            if not mp.exists():
                continue
            m = (imread(mp, 0) > 0).astype(np.uint8)
        if cs["tau"] == "true":
            tau = tau_true * m
        else:
            tau, _, _ = bl.optical_depth(img, m, cfg["beer_lambert"]["gamma"], path_radiance=cs["pr"])
            if name.startswith("tau_imagem (radiância S) | mascara_verdadeira"):
                edges = [0.05, 0.1, 0.2, 0.4, 0.8, 1.5, 3, np.inf]
                for lo, hi in zip(edges[:-1], edges[1:]):
                    s = (gt > 0) & (tau_true >= lo) & (tau_true < hi)
                    if s.any():
                        bins_rows.append({"frame": stem, "faixa_tau": f"{lo}-{hi}", "n": int(s.sum()),
                                          "tau_verdadeiro_med": float(np.median(tau_true[s])),
                                          "tau_estimado_med": float(np.median(tau[s]))})
        prof += bl.transverse_profiles(tau, m, 12, 0.6, "first", cs["sat"])
    p = pd.DataFrame(prof)
    good = p[p.fit_r2 > 0.5]
    fit = bl.fit_power_law(good.x_px.values, good.fit_sigma_px.values) or {}
    res.append({"cenario": name, "perfis_validos": len(good), "a": fit.get("a"), "b": fit.get("b"),
                "b_origem_virtual": fit.get("b_vo"), "r2_loglog": fit.get("r2_loglog"),
                "cv_integral_tau": float(good.tau_integral.std() / good.tau_integral.mean()),
                "b_verdadeiro": truth["sigma_b"]})
bl_df = pd.DataFrame(res)
bl_df.to_csv(out / "validacao_beer_lambert.csv", index=False)
print(bl_df.round(3).to_string(index=False))
tb = pd.DataFrame(bins_rows).groupby("faixa_tau", sort=False).agg(
    n=("n", "sum"), tau_verdadeiro=("tau_verdadeiro_med", "median"), tau_estimado=("tau_estimado_med", "median"))
tb.to_csv(out / "validacao_tau_por_faixa.csv")
print(tb.round(3))

# ------------------------------------------------------- movimento da câmera
cam = pd.read_csv(out / "camera_motion.csv")
gtf = pd.read_csv(resolve("data/synthetic/ground_truth_frames.csv")).set_index("frame_idx")
tx = -(gtf.loc[cam.frame, "cam_dx"].values - gtf.cam_dx.iloc[0])
ty = -(gtf.loc[cam.frame, "cam_dy"].values - gtf.cam_dy.iloc[0])
cm = pd.DataFrame([{
    "registro_ok_frac": cam.ok.mean(),
    "metodo": cam.method.value_counts().to_dict(),
    "erro_medio_dx_px": float(np.abs(cam.T_dx - tx).mean()),
    "erro_medio_dy_px": float(np.abs(cam.T_dy - ty).mean()),
    "erro_sem_compensacao_dx_px": float(np.abs(tx).mean()),
    "erro_sem_compensacao_dy_px": float(np.abs(ty).mean()),
}])
cm.to_csv(out / "validacao_camera.csv", index=False)
print(cm.round(3).to_string(index=False))
