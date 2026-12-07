"""Testes das partes determinísticas do pipeline (rodam em segundos, sem pesos de rede)."""
import datetime as dt
import math

import cv2
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from pluma import beer_lambert as bl
from pluma import camera_motion, tracking
from pluma.dataset import group_split, temporal_blocks
from pluma.era5 import open_meteo_to_dataset, sample
from pluma.evaluate import detection_metrics, seg_metrics
from pluma.features import box_iou, mask_features
from pluma.metadata import VideoMeta
from pluma.synthetic import plume_tau
from pluma.wind import compare_direction, project_to_image, speed_dir_to_uv, uv_to_speed_dir


# ---------------------------------------------------------------- atributos
def _ellipse(angle_deg, W=400, H=300, axes=(120, 30), center=(200, 150)):
    m = np.zeros((H, W), np.uint8)
    # cv2.ellipse usa ângulo horário (y para baixo); nossa convenção é anti-horária visual
    cv2.ellipse(m, center, axes, -angle_deg, 0, 360, 1, -1)
    return m


@pytest.mark.parametrize("ang", [0, 30, -45, 80])
def test_orientation_and_centroid(ang):
    f = mask_features(_ellipse(ang))
    assert f["centroid_u"] == pytest.approx(200, abs=1)
    assert f["centroid_v"] == pytest.approx(150, abs=1)
    assert f["orientation_deg"] == pytest.approx(ang, abs=1.5)
    assert f["eccentricity"] > 0.9


def test_area_and_bbox():
    m = np.zeros((100, 200), np.uint8)
    m[10:30, 50:150] = 1
    f = mask_features(m)
    assert f["area_px"] == 20 * 100
    assert (f["width_px"], f["height_px"]) == (100, 20)
    assert f["aspect_w_h"] == pytest.approx(5)
    assert f["image_fraction"] == pytest.approx(2000 / 20000)


def test_box_iou():
    assert box_iou([0, 0, 10, 10], [0, 0, 10, 10]) == 1
    assert box_iou([0, 0, 10, 10], [5, 0, 15, 10]) == pytest.approx(50 / 150)
    assert box_iou([0, 0, 1, 1], [2, 2, 3, 3]) == 0


# ---------------------------------------------------------------------- vento
def test_wind_conventions():
    # vento de oeste (sopra para leste): u>0, v=0, dir_from=270
    s, d = uv_to_speed_dir(5.0, 0.0)
    assert float(s) == pytest.approx(5) and float(d) == pytest.approx(270)
    # vento de norte: v<0
    s, d = uv_to_speed_dir(0.0, -3.0)
    assert float(d) == pytest.approx(0) or float(d) == pytest.approx(360)
    u, v = speed_dir_to_uv(4.0, 90.0)  # vem de leste -> sopra para oeste
    assert float(u) == pytest.approx(-4) and float(v) == pytest.approx(0, abs=1e-9)


def test_projection_on_image():
    u, v = speed_dir_to_uv(5.0, 270.0)  # sopra para leste
    wr, wf = project_to_image(u, v, 0.0)  # câmera olhando para o norte: leste = direita
    assert wr == pytest.approx(5) and wf == pytest.approx(0, abs=1e-9)
    wr, wf = project_to_image(u, v, 90.0)  # câmera olhando para leste: vento se afasta
    assert wr == pytest.approx(0, abs=1e-9) and wf == pytest.approx(5)
    wr, _ = project_to_image(u, v, 180.0)  # olhando para o sul: leste = esquerda
    assert wr == pytest.approx(-5)


def test_compare_direction():
    r = compare_direction(np.array([2, 3, 1, -1, 4]), 3.0, 1.0)
    assert r["agreement"] == pytest.approx(0.8) and r["status"] == "compatível"
    r = compare_direction(np.array([2, 3]), 0.1, 5.0)
    assert r["status"].startswith("inconclusivo")


# ----------------------------------------------------------------- metadados
def test_metadata_utc(tmp_path):
    p = tmp_path / "m.yaml"
    p.write_text("video_id: v\nrecording: {start_local: '2026-08-20T14:00:00', timezone: America/Sao_Paulo}\n"
                 "location: {lat: -23.2, lon: -45.9}\n", encoding="utf-8")
    m = VideoMeta.load(p)
    assert m.start_utc == dt.datetime(2026, 8, 20, 17, 0, tzinfo=dt.timezone.utc)
    assert m.frame_time_utc(60, 30) == dt.datetime(2026, 8, 20, 17, 0, 2, tzinfo=dt.timezone.utc)
    assert m.missing() == []


def test_metadata_missing(tmp_path):
    p = tmp_path / "m.yaml"
    p.write_text("video_id: v\nrecording: {start_local: null}\nlocation: {lat: null, lon: 1}\n"
                 "camera: {device: TODO}\n", encoding="utf-8")
    miss = VideoMeta.load(p).missing()
    assert "recording.start_local" in miss and "location.lat" in miss and "camera.device (TODO)" in miss


# ------------------------------------------------------------------- divisão
def test_group_split_no_leak():
    groups = [f"g{i // 7}" for i in range(140)]
    a = group_split(groups, {"train": 0.7, "val": 0.15, "test": 0.15}, seed=1)
    df = pd.DataFrame({"g": groups, "s": [a[g] for g in groups]})
    assert (df.groupby("g").s.nunique() == 1).all()
    frac = df.s.value_counts(normalize=True)
    assert set(frac.index) == {"train", "val", "test"}
    assert frac["train"] == pytest.approx(0.7, abs=0.1)


def test_temporal_blocks_gap():
    b = temporal_blocks(np.arange(0, 300), fps=30, block_s=3, gap_s=1)
    assert b[0] is None and b[20] == "bloco_000" and b[95] is None and b[120] == "bloco_001"


# ---------------------------------------------------------------- rastreamento
def _dets(n=10, step=3, du=5.0, skip=()):
    rows = []
    for k in range(n):
        if k in skip:
            continue
        u = 100 + du * k
        rows.append({"frame_idx": k * step, "det_id": 0, "bbox_x0": u - 20, "bbox_y0": 80, "bbox_x1": u + 20,
                     "bbox_y1": 120, "centroid_u": u, "centroid_v": 100.0, "area_px": 1600 + k,
                     "orientation_deg": 10.0})
        # detecção espúria distante
        rows.append({"frame_idx": k * step, "det_id": 1, "bbox_x0": 500, "bbox_y0": 10, "bbox_x1": 510,
                     "bbox_y1": 20, "centroid_u": 505.0, "centroid_v": 15.0, "area_px": 50,
                     "orientation_deg": 0.0})
    return pd.DataFrame(rows)


def test_tracking_and_displacement():
    t = tracking.associate(_dets(), diag=800, max_gap=15)
    tid = tracking.main_track(t)
    main = t[t.track_id == tid]
    assert len(main) == 10 and main.centroid_u.is_monotonic_increasing
    d = tracking.displacements(main, fps=30, max_gap=15)
    assert np.allclose(d.du_px, 5) and np.allclose(d.dv_px, 0)
    assert np.allclose(d.direction_deg, 0)
    assert np.allclose(d.vel_u_px_s, 5 / (3 / 30))


def test_gap_is_not_interpolated():
    t = tracking.associate(_dets(skip=(4, 5, 6)), diag=800, max_gap=6)
    main = t[t.track_id == tracking.main_track(t)]
    d = tracking.displacements(main, fps=30, max_gap=6)
    assert d.gap.sum() >= 1 or t.track_id.nunique() > 2
    assert d.loc[d.gap, "du_px"].isna().all()


def test_camera_compensation_removes_pan():
    """Câmera desloca 4 px/quadro para a esquerda -> cena 'anda' +4 px na imagem.
    A pluma está parada no mundo: após compensar, Δu deve ser ~0."""
    dets = _dets(du=4.0, step=1)
    fids = sorted(dets.frame_idx.unique())
    pair = {(a, b): np.array([[1, 0, 4.0], [0, 1, 0]]) for a, b in zip(fids[:-1], fids[1:])}
    T = tracking.cumulative_transforms(fids, pair)
    t = tracking.associate(dets, diag=800, max_gap=3)
    main = t[t.track_id == tracking.main_track(t)]
    d = tracking.displacements(main, fps=30, max_gap=3, transforms=T)
    assert np.allclose(d.du_px, 0, atol=1e-9)
    assert np.allclose(d.du_raw_px, 4)


def test_estimate_camera_motion():
    rng = np.random.default_rng(0)
    base = (cv2.GaussianBlur(rng.random((300, 400)), (0, 0), 1.5) * 255).astype(np.uint8)
    base = cv2.cvtColor(base, cv2.COLOR_GRAY2BGR)
    M_true = np.float32([[1, 0, 6], [0, 1, -3]])
    moved = cv2.warpAffine(base, M_true, (400, 300), borderMode=cv2.BORDER_REFLECT)
    M, info = camera_motion.estimate_motion(base, moved)
    assert info["ok"]
    assert info["dx"] == pytest.approx(6, abs=0.5) and info["dy"] == pytest.approx(-3, abs=0.5)


# --------------------------------------------------------------- Beer-Lambert
def test_beer_lambert_recovers_tau_and_sigma():
    H, W, gamma = 300, 500, 2.2
    a, b = 0.6, 0.75
    tau_true = plume_tau(H, W, 40, 150, a, b, length_px=440, direction=1, tau_peak=1.5)
    bg = np.full((H, W, 3), 0.6)
    img_lin = bg * np.exp(-tau_true)[..., None]
    img = (np.power(img_lin, 1 / gamma)[..., ::-1] * 255).round().astype(np.uint8)
    mask = (tau_true > 0.02).astype(np.uint8)
    tau, I, I0 = bl.optical_depth(img, mask, gamma=gamma)
    inside = mask > 0
    err = np.median(np.abs(tau[inside] - tau_true[inside]))
    assert err < 0.03
    profs = bl.transverse_profiles(tau, mask, n_profiles=12, source_end="first")
    df = pd.DataFrame(profs)
    good = df[df.fit_r2 > 0.9]
    assert len(good) >= 8
    # x medido a partir da borda da máscara (~ fonte em u=40)
    fit = bl.fit_power_law(good.x_px.values, good.fit_sigma_px.values)
    assert fit["b"] == pytest.approx(b, abs=0.12)
    # conservação: integral transversal aproximadamente constante
    cv = good.tau_integral.std() / good.tau_integral.mean()
    assert cv < 0.25


def test_gaussian_fit_exact():
    s = np.linspace(-50, 50, 101)
    y = bl.gaussian(s, 2.0, 5.0, 8.0, 0.0)  # sem offset
    f = bl.fit_profile(s, y)
    assert f["sigma_px"] == pytest.approx(8, rel=1e-3) and f["r2"] > 0.999
    assert f["integral"] == pytest.approx(2 * 8 * math.sqrt(2 * math.pi), rel=1e-2)


# ---------------------------------------------------------------------- ERA5
def test_era5_sampling_grid():
    t = pd.date_range("2026-08-20T16:00", periods=3, freq="h")
    lat = np.array([-23.0, -23.25, -23.5])
    lon = np.array([-46.0, -45.75])
    u = np.zeros((3, 3, 2))
    u[0], u[1], u[2] = 1.0, 3.0, 5.0
    ds = xr.Dataset({"u10": (("time", "lat", "lon"), u), "v10": (("time", "lat", "lon"), np.zeros_like(u)),
                     "t2m": (("time", "lat", "lon"), np.full_like(u, 300.0))},
                    coords={"time": t, "lat": lat, "lon": lon})
    when = [dt.datetime(2026, 8, 20, 16, 30, tzinfo=dt.timezone.utc)]
    df = sample(ds, -23.2, -45.9, when, "nearest", "linear")
    assert df.u10.iloc[0] == pytest.approx(2.0)
    assert df.wind_dir_from_deg.iloc[0] == pytest.approx(270)
    assert df.t2m_C.iloc[0] == pytest.approx(26.85)
    df = sample(ds, -23.2, -45.9, when, "nearest", "nearest")
    assert df.u10.iloc[0] in (1.0, 3.0)


def test_open_meteo_conversion():
    js = {"latitude": -23.25, "longitude": -45.75, "hourly": {
        "time": ["2026-08-20T16:00", "2026-08-20T17:00"], "wind_speed_10m": [2.0, 4.0],
        "wind_direction_10m": [270, 180], "temperature_2m": [20.0, 21.0], "relative_humidity_2m": [50, 55]}}
    ds = open_meteo_to_dataset(js)
    assert float(ds.u10[0]) == pytest.approx(2.0) and float(ds.v10[1]) == pytest.approx(4.0)
    assert float(ds.t2m[0]) == pytest.approx(293.15)


# ------------------------------------------------------------------ avaliação
def test_metrics():
    gt = [{"x0": 0, "y0": 0, "x1": 10, "y1": 10}]
    pred = [{"x0": 1, "y0": 1, "x1": 10, "y1": 10, "conf": 0.9}, {"x0": 50, "y0": 50, "x1": 60, "y1": 60, "conf": 0.5}]
    m = detection_metrics([(pred, gt), ([], gt)])
    assert (m["tp"], m["fp"], m["fn"]) == (1, 1, 1)
    a = np.zeros((10, 10)); a[:5] = 1
    b = np.zeros((10, 10)); b[:, :5] = 1
    s = seg_metrics(a, b)
    assert s["iou"] == pytest.approx(25 / 75)


def test_phase_fallback_on_smooth_scene():
    """Céu liso (poucos pontos ORB): a correlação de fase deve recuperar a translação."""
    rng = np.random.default_rng(1)
    H, W = 240, 320
    yy, xx = np.mgrid[0:H, 0:W]
    base = 120 + 60 * yy / H + 40 * np.exp(-(((xx - 200) / 40) ** 2 + ((yy - 60) / 15) ** 2))
    base = base + cv2.GaussianBlur(rng.normal(0, 8, (H, W)), (0, 0), 3)
    img = cv2.cvtColor(np.clip(base, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    moved = cv2.warpAffine(img, np.float32([[1, 0, 4], [0, 1, -3]]), (W, H), borderMode=cv2.BORDER_REFLECT)
    M, info = camera_motion.estimate_motion(img, moved)
    assert info["ok"]
    assert info["dx"] == pytest.approx(4, abs=0.7) and info["dy"] == pytest.approx(-3, abs=0.7)


def test_extract_frames_trim(tmp_path):
    """end_s/start_s restringem o trecho sem renumerar os quadros do vídeo original."""
    from pluma.frames import extract_frames
    vp = tmp_path / "v.avi"
    w = cv2.VideoWriter(str(vp), cv2.VideoWriter_fourcc(*"MJPG"), 10, (32, 24))
    for i in range(30):
        w.write(np.full((24, 32, 3), i * 8, np.uint8))
    w.release()
    meta = VideoMeta({"video_id": "t", "recording": {"start_local": "2026-01-01T12:00:00",
                                                     "timezone": "UTC"}})
    df = extract_frames(vp, tmp_path / "f", meta, step=2, start_s=0.5, end_s=2.0)
    assert df.frame_idx.min() == 6 and df.frame_idx.max() == 20
    assert df.t_rel_s.iloc[0] == pytest.approx(0.6)
    assert df.t_utc.iloc[0].startswith("2026-01-01T12:00:00.6")


def test_open_meteo_ifs_substitute_is_labeled():
    """O substituto IFS precisa ficar identificado no produto (não pode passar por ERA5)."""
    js = {"latitude": -22.75, "longitude": -43.25,
          "hourly": {"time": ["2026-12-06T19:00"], "wind_speed_10m": [2.0],
                     "wind_direction_10m": [90.0], "temperature_2m": [20.0]}}
    ds = open_meteo_to_dataset(js, "ecmwf_ifs025")
    assert "IFS" in ds.attrs["source"] and "substituto" in ds.attrs["source"]
    assert float(ds.u10[0]) == pytest.approx(-2.0, abs=1e-6)  # vento DE leste sopra para oeste
    assert "ERA5" in open_meteo_to_dataset(js).attrs["source"]


def test_split_per_source(tmp_path):
    """Cada fonte é dividida à parte: o vídeo tem teste próprio, mesmo ao lado de muitas imagens."""
    from pluma.dataset import build_yolo_dataset
    rows = [{"image": str(tmp_path / f"d{i}.jpg"), "label": str(tmp_path / f"d{i}.txt"),
             "group": f"dfire_{i // 20}", "source": "dfire"} for i in range(2000)]
    rows += [{"image": str(tmp_path / f"v{i}.jpg"), "label": str(tmp_path / f"v{i}.txt"),
              "group": f"video01_bloco_{i // 3:03d}", "source": "video01"} for i in range(30)]
    items = pd.DataFrame(rows)
    build_yolo_dataset(items, tmp_path / "ds", {"train": 0.7, "val": 0.15, "test": 0.15}, 42,
                       source_ratios={"video01": {"train": 0.5, "val": 0.2, "test": 0.3}})
    sp = pd.read_csv(tmp_path / "ds" / "split.csv")
    v = sp[sp.source == "video01"]
    assert (v.split == "test").sum() == 9                                # 3 de 10 blocos
    assert v.groupby("group").split.nunique().max() == 1                # bloco não se divide
