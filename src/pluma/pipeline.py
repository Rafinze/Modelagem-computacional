"""Orquestração das etapas. Cada etapa lê o que a anterior gravou em disco,
registra uma execução em runs/ e grava resultados em outputs/<video_id>/."""
from __future__ import annotations

import json
import math
from pathlib import Path

import cv2

from .imgio import imread, imwrite
import numpy as np
import pandas as pd
import yaml

from . import beer_lambert as bl
from . import camera_motion, tracking, viz
from .config import resolve
from .detect import detect_frames, detect_image, load_detector, read_yolo_labels
from .evaluate import detection_metrics, seg_metrics, summarize
from .explog import Run
from .features import box_iou, mask_features, to_physical
from .frames import extract_frames, load_frames_table, video_info
from .metadata import VideoMeta
from .segment import segment_boxes


# ------------------------------------------------------------------ helpers
def _ctx(cfg):
    meta = VideoMeta.load(cfg["video"]["metadata"])
    vid = meta.video_id
    frames_dir = resolve(cfg["paths"]["frames"]) / vid
    out = resolve(cfg["paths"]["outputs"]) / vid
    out.mkdir(parents=True, exist_ok=True)
    (out / "figs").mkdir(exist_ok=True)
    return meta, vid, frames_dir, out


def _fps(cfg, meta):
    try:
        return video_info(resolve(cfg["video"]["path"]))["fps"]
    except FileNotFoundError:
        return float(meta.raw.get("camera", {}).get("fps", 30))


def _jdump(obj, path):
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=_js), encoding="utf-8")


def _js(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, float) and math.isnan(o):
        return None
    return str(o)


def _annotations_dir(vid):
    return resolve("data/annotations") / vid


def _frame_masks(out: Path, stem: str) -> list[np.ndarray]:
    return [imread(str(p), 0) for p in sorted((out / "masks").glob(f"{stem}_d*.png"))]


# -------------------------------------------------------------------- etapas
def extract_step(cfg):
    meta, vid, frames_dir, out = _ctx(cfg)
    video = resolve(cfg["video"]["path"])
    with Run(cfg, "extract", {"video": video, "step": cfg["video"]["frame_step"]}) as run:
        info = video_info(video)
        missing = meta.missing()
        df = extract_frames(video, frames_dir, meta, cfg["video"]["frame_step"], cfg["video"].get("max_side"),
                            start_s=cfg["video"].get("start_s"), end_s=cfg["video"].get("end_s"))
        summary = {"video_id": vid, "video": str(cfg["video"]["path"]), **info,
                   "frames_extracted": len(df), "frame_step": cfg["video"]["frame_step"],
                   "trecho_s": [cfg["video"].get("start_s"), cfg["video"].get("end_s")],
                   "start_utc": meta.start_utc.isoformat() if meta.start_utc else None,
                   "lat": meta.lat, "lon": meta.lon, "metadados_faltando": missing}
        _jdump(summary, out / "video_info.json")
        run.log_metric(frames=len(df), duration_s=info["duration_s"], metadados_faltando=len(missing))
        run.add_artifact(frames_dir / "frames.csv")
        if missing:
            print("[AVISO] metadados incompletos:", ", ".join(missing))
        print(f"[extract] {len(df)} quadros -> {frames_dir}")
    return df


def detect_step(cfg):
    meta, vid, frames_dir, out = _ctx(cfg)
    frames = load_frames_table(frames_dir)
    with Run(cfg, "detect", {"backend": cfg["detector"]["backend"], "conf": cfg["detector"]["conf"]}) as run:
        labels = _annotations_dir(vid) / "labels" if cfg["detector"]["backend"] == "manual" else None
        det = detect_frames(frames_dir, frames, cfg, labels)
        det.to_csv(out / "detections.csv", index=False)
        n_with = det.frame_idx.nunique() if not det.empty else 0
        run.log_metric(detections=len(det), frames=len(frames), frames_with_detection=n_with,
                       detection_rate=n_with / max(1, len(frames)))
        run.add_artifact(out / "detections.csv")
        print(f"[detect] {len(det)} detecções em {n_with}/{len(frames)} quadros")
    return det


def segment_step(cfg):
    meta, vid, frames_dir, out = _ctx(cfg)
    frames = load_frames_table(frames_dir).set_index("frame_idx")
    det = pd.read_csv(out / "detections.csv")
    mdir = out / "masks"
    mdir.mkdir(exist_ok=True)
    for p in mdir.glob("*.png"):
        p.unlink()
    # Máscaras manuais são REFERÊNCIA para a avaliação. Por padrão não substituem a saída do
    # segmentador; senão a avaliação compararia a máscara manual com ela mesma (IoU = 1).
    use_manual = bool(cfg["segmenter"].get("use_manual_masks", False))
    manual = _annotations_dir(vid) / "masks"
    mpp = cfg.get("camera", {}).get("meters_per_pixel")
    rows = []
    figdir = out / "figs" / "segmentacao"
    figdir.mkdir(parents=True, exist_ok=True)
    with Run(cfg, "segment", {"backend": cfg["segmenter"]["backend"]}) as run:
        groups = list(det.groupby("frame_idx"))
        show = set(f for f, _ in groups[:: max(1, len(groups) // 8)]) if groups else set()
        n_manual = 0
        for fidx, g in groups:
            fr = frames.loc[fidx]
            img = imread(str(frames_dir / fr.file))
            boxes = g.sort_values("det_id").to_dict("records")
            stem = Path(fr.file).stem
            man = manual / f"{stem}.png"
            if use_manual and man.exists():
                masks = [(imread(str(man), 0) > 127).astype(np.uint8)] * 1
                boxes = boxes[:1]
                n_manual += 1
            else:
                masks = segment_boxes(img, boxes, cfg)
            feats = []
            for b, m in zip(boxes, masks):
                f = mask_features(m)
                if f is None:
                    continue
                imwrite(str(mdir / f"{stem}_d{int(b['det_id'])}.png"), m * 255)
                f.update(to_physical(f, mpp))
                feats.append(f)
                rows.append({"frame_idx": fidx, "file": fr.file, "t_rel_s": fr.t_rel_s, "t_utc": fr.t_utc,
                             "det_id": int(b["det_id"]), "conf": b["conf"],
                             "mask_source": "manual" if man.exists() else cfg["segmenter"]["backend"], **f})
            if fidx in show:
                imwrite(str(figdir / f"{stem}.jpg"), viz.overlay(img, boxes, masks, feats))
        feat = pd.DataFrame(rows)
        feat.to_csv(out / "features.csv", index=False)
        run.log_metric(masks=len(feat), manual_masks=n_manual,
                       **summarize(feat, ["area_px", "orientation_deg", "image_fraction"]) if not feat.empty else {})
        run.add_artifact(out / "features.csv")
        print(f"[segment] {len(feat)} máscaras ({n_manual} revisadas à mão)")
    return feat


def track_step(cfg):
    meta, vid, frames_dir, out = _ctx(cfg)
    frames = load_frames_table(frames_dir)
    feat = pd.read_csv(out / "features.csv")
    fps = _fps(cfg, meta)
    tcfg = cfg["tracking"]
    step = cfg["video"]["frame_step"]
    W, H = int(frames.width.iloc[0]), int(frames.height.iloc[0])
    with Run(cfg, "track", tcfg) as run:
        trk = tracking.associate(feat, math.hypot(W, H), tcfg["max_centroid_dist_frac"],
                                 tcfg["min_iou"], tcfg["max_gap_frames"] * step)
        # movimento da câmera: cada quadro é registrado DIRETAMENTE contra um quadro de
        # referência (sem acumular erro). Se o registro falhar (ex.: panorâmica grande),
        # encadeia com o quadro anterior e passa a usar o quadro atual como nova referência.
        cam_rows, T = [], None
        fids = frames.frame_idx.tolist()
        if tcfg.get("compensate_camera_motion", True):
            T = {}
            ref = prev = None
            for _, fr in frames.iterrows():
                img = imread(str(frames_dir / fr.file))
                ms = _frame_masks(out, Path(fr.file).stem)
                ex = np.maximum.reduce(ms) if ms else None
                f = fr.frame_idx
                if ref is None:
                    T[f] = np.eye(3)
                    ref = (f, img, ex)
                else:
                    M, info = camera_motion.estimate_motion(ref[1], img, ref[2], ex)
                    if info["ok"]:
                        T[f] = np.vstack([M, [0, 0, 1]]) @ T[ref[0]]
                        mode = "referencia"
                    else:
                        M, info = camera_motion.estimate_motion(prev[1], img, prev[2], ex)
                        T[f] = np.vstack([M, [0, 0, 1]]) @ T[prev[0]]
                        mode = "encadeado"
                        ref = (f, img, ex)
                    cam_rows.append({"frame": f, "ref_frame": ref[0] if mode == "referencia" else prev[0],
                                     "modo": mode, **info, "T_dx": T[f][0, 2], "T_dy": T[f][1, 2]})
                prev = (f, img, ex)
        pd.DataFrame(cam_rows).to_csv(out / "camera_motion.csv", index=False)
        tid = tracking.main_track(trk)
        trk.to_csv(out / "tracks.csv", index=False)
        main = trk[trk.track_id == tid].copy() if tid is not None else trk.iloc[0:0]
        disp = tracking.displacements(main, fps, tcfg["max_gap_frames"] * step, T) if len(main) > 1 else pd.DataFrame()
        disp.to_csv(out / "displacements.csv", index=False)
        if len(main) > 1:
            st = []
            for _, r in main.iterrows():
                p = np.linalg.inv(T[r.frame_idx]) @ [r.centroid_u, r.centroid_v, 1] if T else [r.centroid_u, r.centroid_v]
                st.append(p[:2])
            main["centroid_u_stab"], main["centroid_v_stab"] = [s[0] for s in st], [s[1] for s in st]
            main["u_stab"], main["v_stab"] = main.centroid_u_stab, main.centroid_v_stab
            main.to_csv(out / "main_track.csv", index=False)
            viz.timeseries(main, out / "figs" / "series_temporais.png", f"{vid}: trilha principal #{tid}")
            last = imread(str(frames_dir / main.file.iloc[0]))
            viz.trajectory(main, disp, last, out / "figs" / "trajetoria.png")
            net = tracking.net_displacement(main, T)
        else:
            net = {}
        gaps = int(disp.gap.sum()) if not disp.empty else 0
        cam_ok = float(np.mean([c["ok"] for c in cam_rows])) if cam_rows else float("nan")
        cam_ref = float(np.mean([c["modo"] == "referencia" for c in cam_rows])) if cam_rows else float("nan")
        summary = {
            "tracks": int(trk.track_id.nunique()) if not trk.empty else 0, "main_track": tid,
            "main_track_observations": int(len(main)),
            "coverage": len(main) / max(1, len(frames)), "gaps": gaps,
            "camera_motion_ok_frac": cam_ok,
            "camera_registered_to_reference_frac": cam_ref,
            "mean_abs_du_px_per_step": float(disp.du_px.abs().mean()) if not disp.empty else None,
            "mean_du_px_s": float(disp.vel_u_px_s.mean()) if not disp.empty else None,
            "mean_dv_px_s": float(disp.vel_v_px_s.mean()) if not disp.empty else None,
            "net_displacement": net,
            "area_cv": float(main.area_px.std() / main.area_px.mean()) if len(main) > 1 else None,
            "orientation_std_deg": float(main.orientation_deg.std()) if len(main) > 1 else None,
        }
        _jdump(summary, out / "tracking_summary.json")
        run.log_metric(**{k: v for k, v in summary.items() if not isinstance(v, dict)})
        print(f"[track] trilha principal {tid}: {len(main)} observações, {gaps} lacunas, "
              f"deslocamento líquido {net}")
    return summary


def era5_step(cfg):
    from . import era5
    from .wind import compare_direction, project_to_image

    meta, vid, frames_dir, out = _ctx(cfg)
    if not meta.has_space_time():
        msg = "metadados sem local/data/hora: preencha " + cfg["video"]["metadata"]
        print("[era5] PULADO -", msg)
        _jdump({"status": "pulado", "motivo": msg}, out / "wind_comparison.json")
        return None
    frames = load_frames_table(frames_dir)
    with Run(cfg, "era5", cfg["era5"]) as run:
        times = pd.to_datetime(frames.t_utc, format="ISO8601").tolist()
        ds = era5.load_for_video(cfg, meta.lat, meta.lon, min(times), max(times), out)
        df = era5.sample(ds, meta.lat, meta.lon, times, cfg["era5"]["spatial"], cfg["era5"]["temporal"])
        df.insert(0, "frame_idx", frames.frame_idx.values)
        df.to_csv(out / "era5_frames.csv", index=False)
        if df[["u10", "v10"]].isna().all().all():
            # O ERA5 é publicado com cerca de 5 dias de atraso: datas recentes vêm vazias.
            msg = (f"ERA5 ainda indisponível para {min(times):%Y-%m-%d %H:%M} UTC "
                   "(atraso de publicação de ~5 dias); rode de novo a etapa era5 depois")
            print("[era5] PENDENTE -", msg)
            _jdump({"status": "pendente", "motivo": msg}, out / "wind_comparison.json")
            run.log_metric(era5_disponivel=False)
            return None
        az = cfg.get("camera", {}).get("azimuth_deg")
        az = az if az is not None else meta.azimuth_deg
        u, v = float(df.u10.mean()), float(df.v10.mean())
        res = {"product": ds.attrs.get("source", "ERA5 reanalysis-era5-single-levels"),
               "grid_point": df.attrs.get("grid_point") or {"lat": ds.attrs.get("grid_latitude"),
                                                             "lon": ds.attrs.get("grid_longitude")},
               "camera_lat": meta.lat, "camera_lon": meta.lon,
               "u10_ms": u, "v10_ms": v, "wind_speed_ms": float(df.wind_speed_ms.mean()),
               "wind_dir_from_deg": float(df.wind_dir_from_deg.mean()),
               "t2m_C": float(df.t2m_C.mean()) if "t2m_C" in df else None,
               "camera_azimuth_deg": az}
        disp_p = out / "displacements.csv"
        disp = pd.read_csv(disp_p) if disp_p.exists() and disp_p.stat().st_size > 5 else pd.DataFrame()
        if az is None:
            res["comparison"] = {"status": "inconclusivo: azimute da câmera desconhecido "
                                           "(preencha camera.azimuth_deg nos metadados)"}
        elif disp.empty:
            res["comparison"] = {"status": "sem deslocamentos"}
        else:
            wr, wf = project_to_image(u, v, az)
            res["comparison"] = compare_direction(disp.du_px.values, float(wr), float(wf))
        _jdump(res, out / "wind_comparison.json")
        if not disp.empty:
            viz.wind_figure(disp, {**res.get("comparison", {}), "camera_azimuth_deg": az}, df,
                            out / "figs" / "vento_vs_deslocamento.png")
        run.log_metric(wind_speed_ms=res["wind_speed_ms"], wind_dir_from_deg=res["wind_dir_from_deg"],
                       status=res["comparison"].get("status"), agreement=res["comparison"].get("agreement"))
        print(f"[era5] vento {res['wind_speed_ms']:.1f} m/s de {res['wind_dir_from_deg']:.0f}° -> "
              f"{res['comparison'].get('status')}")
    return res


def beer_lambert_step(cfg, n_frames: int = 10):
    meta, vid, frames_dir, out = _ctx(cfg)
    mt = out / "main_track.csv"
    if not mt.exists():
        print("[beer-lambert] sem trilha principal")
        return None
    main = pd.read_csv(mt)
    bcfg = cfg["beer_lambert"]
    sel = main.iloc[np.linspace(0, len(main) - 1, min(n_frames, len(main))).astype(int)]
    rows = []
    with Run(cfg, "beer_lambert", bcfg) as run:
        for i, (_, r) in enumerate(sel.iterrows()):
            img = imread(str(frames_dir / r.file))
            mp = out / "masks" / f"{Path(r.file).stem}_d{int(r.det_id)}.png"
            m = (imread(str(mp), 0) > 0).astype(np.uint8)
            tau, I, I0 = bl.optical_depth(img, m, bcfg["gamma"], bcfg["inpaint_radius"], bcfg.get("background", "poly"),
                                          bcfg.get("path_radiance", "auto"))
            sign = 1.0
            if np.median(tau[m > 0]) < 0:  # fumaça mais clara que o fundo (espalhamento)
                tau, sign = -tau, -1.0
            profs = bl.transverse_profiles(tau, m, bcfg["n_profiles"], bcfg["profile_half_width_frac"],
                                           bcfg.get("source_end", "auto"), bcfg.get("tau_sat"))
            for p in profs:
                rows.append({"frame_idx": r.frame_idx, "t_rel_s": r.t_rel_s, "tau_sign": sign, **p})
            if i in (0, len(sel) // 2, len(sel) - 1):
                viz.tau_figure(img, tau, profs, out / "figs" / f"tau_{Path(r.file).stem}.png")
        prof = pd.DataFrame(rows)
        prof.to_csv(out / "beer_lambert_profiles.csv", index=False)
        good = prof[(prof.get("fit_r2", pd.Series(dtype=float)) > 0.5)] if "fit_r2" in prof else prof.iloc[0:0]
        fit = bl.fit_power_law(good.x_px.values, good.fit_sigma_px.values) if not good.empty else None
        truth = None
        tp = cfg.get("evaluation", {}).get("truth")
        if tp and resolve(tp).exists():
            truth = yaml.safe_load(resolve(tp).read_text(encoding="utf-8"))
        viz.sigma_figure(prof if "fit_sigma_px" in prof else prof.assign(fit_sigma_px=np.nan),
                         fit, out / "figs" / "sigma_vs_x.png", truth)
        ti = good.tau_integral if not good.empty else pd.Series(dtype=float)
        res = {"profiles": len(prof), "good_fits_r2>0.5": len(good), "power_law": fit,
               "median_profile_r2": float(prof.fit_r2.median()) if "fit_r2" in prof else None,
               "tau_integral_cv": float(ti.std() / ti.mean()) if len(ti) > 1 else None,
               "scattering_frames": int((prof.tau_sign < 0).groupby(prof.frame_idx).any().sum()) if not prof.empty else 0,
               "truth": {"a": truth["sigma_a"], "b": truth["sigma_b"]} if truth else None}
        _jdump(res, out / "beer_lambert.json")
        run.log_metric(**{k: v for k, v in res.items() if not isinstance(v, dict)},
                       **({"b_est": fit["b"], "a_est": fit["a"]} if fit else {}))
        print(f"[beer-lambert] {len(good)}/{len(prof)} perfis gaussianos (R²>0,5); lei de potência: {fit}")
    return res


def superres_step(cfg):
    from . import superres as sr

    meta, vid, frames_dir, out = _ctx(cfg)
    scfg = cfg["superres"]
    det = pd.read_csv(out / "detections.csv")
    frames = load_frames_table(frames_dir).set_index("frame_idx")
    fids = sorted(det.frame_idx.unique())
    fids = [fids[i] for i in np.linspace(0, len(fids) - 1, min(scfg["max_frames"], len(fids))).astype(int)] if fids else []
    model = load_detector(cfg)
    resolver = None
    try:
        w = sr.download_weights(scfg["model"], resolve(scfg["weights"]))
        resolver = sr.SuperResolver(w)
    except Exception as e:  # sem spandrel / sem internet
        print(f"[superres] rede de SR indisponível ({e!r}); só bicúbica será avaliada")
    rows = []
    figdir = out / "figs" / "superres"
    figdir.mkdir(parents=True, exist_ok=True)
    with Run(cfg, "superres", scfg) as run:
        for k, fidx in enumerate(fids):
            fr = frames.loc[fidx]
            img = imread(str(frames_dir / fr.file))
            Wh = (img.shape[1], img.shape[0])
            ref_b, ref_m = _best_det_mask(model, img, cfg)
            small = sr.degrade(img, scfg["downscale"])
            variants = {"baixa_res": sr.match_size(cv2.resize(small, Wh, interpolation=cv2.INTER_NEAREST), Wh),
                        "bicubica": sr.bicubic_up(small, Wh)}
            if resolver is not None:
                up = small
                while up.shape[1] < Wh[0]:
                    up = resolver(up)
                variants["real_esrgan"] = sr.match_size(up, Wh)
            for name, im in variants.items():
                b, m = _best_det_mask(model, im, cfg)
                rec = {"frame_idx": fidx, "variant": name, "detected": b is not None,
                       "box_iou_vs_ref": box_iou(_bb(b), _bb(ref_b)) if b and ref_b else np.nan,
                       "mask_iou_vs_ref": seg_metrics(m, ref_m)["iou"] if m is not None and ref_m is not None else np.nan,
                       "conf": b["conf"] if b else np.nan,
                       "psnr_vs_original": float(cv2.PSNR(img, im))}
                if m is not None and ref_m is not None:
                    fm, fr_ = mask_features(m), mask_features(ref_m)
                    if fm and fr_:
                        rec["area_ratio_vs_ref"] = fm["area_px"] / fr_["area_px"]
                        rec["centroid_err_px"] = math.hypot(fm["centroid_u"] - fr_["centroid_u"],
                                                            fm["centroid_v"] - fr_["centroid_v"])
                rows.append(rec)
                if k < 3:
                    imwrite(str(figdir / f"{Path(fr.file).stem}_{name}.jpg"),
                                viz.overlay(im, [b] if b else [], [m] if m is not None else None))
        df = pd.DataFrame(rows)
        df.to_csv(out / "superres.csv", index=False)
        agg = df.groupby("variant").agg(
            deteccao=("detected", "mean"), box_iou=("box_iou_vs_ref", "mean"),
            mask_iou=("mask_iou_vs_ref", "mean"), psnr=("psnr_vs_original", "mean"),
            conf=("conf", "mean")).round(3) if not df.empty else pd.DataFrame()
        agg.to_csv(out / "superres_resumo.csv")
        run.log_metric(**{f"{v}_{c}": agg.loc[v, c] for v in agg.index for c in agg.columns})
        print("[superres]\n" + agg.to_string())
    return agg


def _bb(b):
    return [b["x0"], b["y0"], b["x1"], b["y1"]]


def _best_det_mask(model, img, cfg):
    dets = detect_image(model, img, cfg)
    if not dets:
        return None, None
    b = max(dets, key=lambda d: d["conf"])
    m = segment_boxes(img, [b], cfg)[0]
    return b, m


def evaluate_step(cfg):
    """Compara com referência: gabarito sintético ou anotações manuais."""
    meta, vid, frames_dir, out = _ctx(cfg)
    frames = load_frames_table(frames_dir)
    det = pd.read_csv(out / "detections.csv")
    ecfg = cfg.get("evaluation", {})
    gt_masks = resolve(ecfg["gt_masks_dir"]) if ecfg.get("gt_masks_dir") else _annotations_dir(vid) / "masks"
    gt_labels = _annotations_dir(vid) / "labels"
    # Quadros do vídeo usados no treino/validação do detector não entram na métrica de
    # detecção (vazamento). Desligue com evaluation.exclude_training_frames: false para
    # detectores que não viram o vídeo (zero-shot ou treinado só com D-Fire).
    # Se o vídeo entrou no dataset, só os quadros do TESTE contam. Os de treino/validação e os
    # descartados nas fronteiras dos blocos (vizinhos de quadros de treino) ficam de fora.
    test_only = None
    split_p = resolve(cfg["train"]["data_yaml"]).parent / "split.csv"
    if ecfg.get("exclude_training_frames", True) and split_p.exists():
        sp = pd.read_csv(split_p)
        sp = sp[sp.source == vid]
        if len(sp):
            test_only = {Path(x).stem for x in sp[sp.split == "test"].image}
    excl = test_only is not None
    per_img, seg, n_excl = [], [], 0
    with Run(cfg, "evaluate", {"gt_masks": gt_masks, "gt_labels": gt_labels,
                               "exclude_training_frames": bool(excl)}) as run:
        for _, fr in frames.iterrows():
            stem = Path(fr.file).stem
            gm_p = gt_masks / f"{stem}.png"
            gl_p = gt_labels / f"{stem}.txt"
            gt_box, gt_mask = None, None
            if gm_p.exists():
                gt_mask = (imread(str(gm_p), 0) > 127).astype(np.uint8)
            if gl_p.exists() and cfg["detector"]["backend"] != "manual":
                gt_box = read_yolo_labels(gl_p, int(fr.width), int(fr.height))
            elif gt_mask is not None:
                f = mask_features(gt_mask)
                gt_box = [{"x0": f["bbox_x0"], "y0": f["bbox_y0"], "x1": f["bbox_x1"], "y1": f["bbox_y1"]}] if f else []
            if gt_box is None:
                continue
            pred = det[det.frame_idx == fr.frame_idx][["x0", "y0", "x1", "y1", "conf"]].to_dict("records")
            if test_only is not None and stem not in test_only:
                n_excl += 1
            else:
                per_img.append((pred, gt_box))
            if gt_mask is not None:
                ms = _frame_masks(out, stem)
                pm = np.maximum.reduce(ms) if ms else np.zeros_like(gt_mask)
                pm = (pm > 0).astype(np.uint8)
                if pm.shape != gt_mask.shape:
                    pm = cv2.resize(pm, gt_mask.shape[::-1], interpolation=cv2.INTER_NEAREST)
                seg.append({"frame_idx": fr.frame_idx, **seg_metrics(pm, gt_mask)})
        if not per_img and not seg:
            print("[evaluate] nenhuma referência encontrada (anote quadros em data/annotations/<video>/)")
            return None
        dm = detection_metrics(per_img) if per_img else {}
        dm["n_quadros"] = len(per_img)
        dm["quadros_excluidos_por_treino"] = n_excl
        sdf = pd.DataFrame(seg)
        sdf.to_csv(out / "segmentation_eval.csv", index=False)
        res = {"detection@0.5": dm, "segmentation": summarize(sdf, ["iou", "dice", "area_ratio"]) if seg else None}
        _jdump(res, out / "evaluation.json")
        run.log_metric(**{f"det_{k}": v for k, v in dm.items()},
                       **({f"seg_{k}": v for k, v in res["segmentation"].items()} if seg else {}))
        print(f"[evaluate] detecção em {len(per_img)} quadros ({n_excl} fora do teste do vídeo): "
              + (f"P={dm['precision']:.3f} R={dm['recall']:.3f} F1={dm['f1']:.3f}" if per_img else "—")
              + (f" | IoU máscara média={res['segmentation']['iou_mean']:.3f}" if seg else ""))
    return res


STEPS = {
    "extract": extract_step, "detect": detect_step, "segment": segment_step, "track": track_step,
    "era5": era5_step, "beer-lambert": beer_lambert_step, "superres": superres_step,
    "evaluate": evaluate_step,
}
ORDER = ["extract", "detect", "segment", "track", "era5", "beer-lambert", "evaluate"]
