"""Figuras do pipeline (matplotlib, sem interface gráfica)."""
from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

BLUE, ORANGE, GRAY = "#1f5fa8", "#d9822b", "#8a8a8a"


def overlay(img: np.ndarray, boxes: list[dict], masks: list[np.ndarray] | None = None,
            feats: list[dict] | None = None, label: str = "pluma") -> np.ndarray:
    out = img.copy()
    if masks:
        color = np.zeros_like(out)
        for m in masks:
            color[m > 0] = (40, 160, 255)
        out = cv2.addWeighted(out, 1.0, color, 0.45, 0)
        for m in masks:
            cnts, _ = cv2.findContours((m > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(out, cnts, -1, (0, 200, 255), 1)
    for b in boxes:
        p0, p1 = (int(b["x0"]), int(b["y0"])), (int(b["x1"]), int(b["y1"]))
        cv2.rectangle(out, p0, p1, (60, 220, 60), 2)
        cv2.putText(out, f"{label} {b.get('conf', 1):.2f}", (p0[0], max(12, p0[1] - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (60, 220, 60), 1, cv2.LINE_AA)
    for f in feats or []:
        c = (int(f["centroid_u"]), int(f["centroid_v"]))
        cv2.circle(out, c, 4, (0, 0, 255), -1)
        L = 0.4 * f["major_axis_px"]
        a = np.radians(f["orientation_deg"])
        d = (int(L * np.cos(a)), int(-L * np.sin(a)))
        cv2.line(out, (c[0] - d[0], c[1] - d[1]), (c[0] + d[0], c[1] + d[1]), (0, 0, 255), 2)
    return out


def timeseries(feat: pd.DataFrame, path: Path, title: str = "") -> None:
    cols = [("area_px", "Área aparente (px)"), ("orientation_deg", "Orientação (°)"),
            ("centroid_u", "Centroide u (px)"), ("centroid_v", "Centroide v (px)"),
            ("aspect_w_h", "Largura / altura"), ("image_fraction", "Fração da imagem")]
    fig, axs = plt.subplots(3, 2, figsize=(10, 8), sharex=True)
    for ax, (c, lab) in zip(axs.ravel(), cols):
        if c in feat:
            ax.plot(feat.t_rel_s, feat[c], ".-", color=BLUE, ms=3, lw=1)
            if c.startswith("centroid") and f"{c}_stab" in feat:
                ax.plot(feat.t_rel_s, feat[f"{c}_stab"], "-", color=ORANGE, lw=1, label="estabilizado")
                ax.legend(fontsize=8, frameon=False)
        ax.set_ylabel(lab, fontsize=9)
        ax.grid(alpha=0.3)
    for ax in axs[-1]:
        ax.set_xlabel("tempo desde o início (s)")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def trajectory(track: pd.DataFrame, disp: pd.DataFrame, img: np.ndarray, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 6 * img.shape[0] / img.shape[1]))
    ax.imshow(img[..., ::-1], alpha=0.6)
    if "u_stab" in track:
        ax.plot(track.u_stab, track.v_stab, "-", color=ORANGE, lw=2, label="centroide estabilizado")
    ax.plot(track.centroid_u, track.centroid_v, ".", color=BLUE, ms=3, label="centroide bruto")
    ax.legend(loc="lower right", fontsize=8)
    ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def tau_figure(img, tau, profiles: list[dict], path: Path) -> None:
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.5))
    axs[0].imshow(img[..., ::-1])
    axs[0].set_title("Quadro")
    im = axs[1].imshow(tau, cmap="magma", vmin=0, vmax=np.nanpercentile(tau[tau > 0], 99) if (tau > 0).any() else 1)
    for p in profiles:
        axs[1].plot(p["u"], p["v"], "c+", ms=8)
    axs[1].set_title("Profundidade óptica τ = -ln[(I-S)/(I₀-S)]")
    fig.colorbar(im, ax=axs[1], fraction=0.046)
    for a in axs:
        a.set_axis_off()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def sigma_figure(prof: pd.DataFrame, fit: dict | None, path: Path, truth: dict | None = None) -> None:
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    ok = prof.dropna(subset=["fit_sigma_px"])
    axs[0].scatter(ok.x_px, ok.fit_sigma_px, s=12, color=BLUE, alpha=0.6, label="σ medido (perfis)")
    if fit:
        x = np.linspace(max(1, ok.x_px.min()), ok.x_px.max(), 100)
        axs[0].plot(x, fit["a"] * x ** fit["b"], color=ORANGE, lw=2,
                    label=f"ajuste σ = {fit['a']:.2f}·x^{fit['b']:.2f}")
    if truth:
        x = np.linspace(max(1, ok.x_px.min()), ok.x_px.max(), 100)
        x_src = x + truth.get("x_offset", 0)
        axs[0].plot(x, truth["sigma_a"] * x_src ** truth["sigma_b"], "--", color=GRAY, label="verdadeiro (sintético)")
    axs[0].set_xlabel("distância ao longo do eixo x (px)")
    axs[0].set_ylabel("σ (px)")
    axs[0].legend(fontsize=8)
    axs[0].grid(alpha=0.3)
    axs[1].scatter(ok.x_px, ok.tau_integral, s=12, color=BLUE, alpha=0.6)
    axs[1].set_xlabel("distância ao longo do eixo x (px)")
    axs[1].set_ylabel("∫ τ ds  (∝ Q/U)")
    axs[1].set_title("Conservação: deve ser ~constante", fontsize=10)
    axs[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def wind_figure(disp: pd.DataFrame, cmp: dict, era: pd.DataFrame, path: Path) -> None:
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    d = disp.dropna(subset=["du_px"])
    axs[0].hist(d.du_px, bins=20, color=BLUE, alpha=0.8)
    axs[0].axvline(0, color="k", lw=1)
    sign = np.sign(cmp.get("wind_right_ms", 0))
    axs[0].set_title(f"Δu da pluma (px/passo); vento → {'direita' if sign > 0 else 'esquerda'}", fontsize=10)
    axs[0].set_xlabel("Δu estabilizado (px)")
    axs[1].remove()
    ax = fig.add_subplot(1, 2, 2, projection="polar")
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    if not era.empty:
        to = np.radians((era.wind_dir_from_deg.mean() + 180) % 360)
        ax.annotate("", xy=(to, era.wind_speed_ms.mean()), xytext=(0, 0),
                    arrowprops=dict(color=ORANGE, width=2))
        ax.set_title(f"Vento ERA5 (para onde sopra)\n{era.wind_speed_ms.mean():.1f} m/s, "
                     f"de {era.wind_dir_from_deg.mean():.0f}°", fontsize=10)
    if cmp.get("camera_azimuth_deg") is not None:
        az = np.radians(cmp["camera_azimuth_deg"])
        r = max(1.0, era.wind_speed_ms.max() if not era.empty else 1)
        ax.plot([az, az], [0, r], color=GRAY, ls="--", label="visada da câmera")
        ax.legend(loc="lower left", fontsize=8, bbox_to_anchor=(-0.2, -0.15))
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
