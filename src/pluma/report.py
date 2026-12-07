"""Relatório Markdown automático com os resultados de um vídeo."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .config import resolve
from .metadata import VideoMeta


def _load(p: Path):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _f(x, nd=2):
    if x is None:
        return "—"
    try:
        return f"{float(x):.{nd}f}"
    except (TypeError, ValueError):
        return str(x)


def write_report(cfg) -> Path:
    meta = VideoMeta.load(cfg["video"]["metadata"])
    vid = meta.video_id
    out = resolve(cfg["paths"]["outputs"]) / vid
    info = _load(out / "video_info.json") or {}
    trk = _load(out / "tracking_summary.json") or {}
    wind = _load(out / "wind_comparison.json") or {}
    bl = _load(out / "beer_lambert.json") or {}
    ev = _load(out / "evaluation.json")
    L = [f"# Relatório — {vid}", "",
         "_Gerado automaticamente por `python -m pluma report`. Medidas em pixels são APARENTES._", "",
         "## 1. Dados e metadados", "",
         "| Campo | Valor |", "|---|---|",
         f"| Fonte | {meta.raw.get('source', {}).get('type')} |",
         f"| Início (UTC) | {info.get('start_utc')} |",
         f"| Fuso original | {meta.timezone} |",
         f"| Local (lat, lon) | {meta.lat}, {meta.lon} (± {meta.raw.get('location', {}).get('uncertainty_m')} m) |",
         f"| Câmera | {meta.raw.get('camera', {}).get('device')} — {info.get('width')}×{info.get('height')} @ {_f(info.get('fps'), 1)} fps |",
         f"| Duração | {_f(info.get('duration_s'), 1)} s; {info.get('frames_extracted')} quadros analisados (1 a cada {info.get('frame_step')}) |",
         ""]
    if info.get("metadados_faltando"):
        L += [f"> **Metadados faltando:** {', '.join(info['metadados_faltando'])}", ""]
    L += ["## 2. Detecção e segmentação", ""]
    if ev:
        d = ev["detection@0.5"]
        if d.get("precision") is not None:
            L += [f"- Detecção (IoU ≥ 0,5) em {d['images']} quadros de referência: precisão **{_f(d['precision'], 3)}**, "
                  f"revocação **{_f(d['recall'], 3)}**, F1 **{_f(d['f1'], 3)}**."]
        if d.get("quadros_excluidos_por_treino"):
            L += [f"- {d['quadros_excluidos_por_treino']} quadros anotados ficaram fora da métrica de detecção "
                  "porque não estão no teste do vídeo (treino, validação ou fronteira de bloco)."]
        if ev.get("segmentation"):
            s = ev["segmentation"]
            L += [f"- Segmentação: IoU médio **{_f(s.get('iou_mean'), 3)}** (mediana {_f(s.get('iou_median'), 3)}), "
                  f"Dice médio {_f(s.get('dice_mean'), 3)}, razão de área {_f(s.get('area_ratio_mean'), 2)}."]
    else:
        L += ["- Sem quadros de referência anotados: métricas de detecção/segmentação não calculadas."]
    segs = sorted((out / "figs" / "segmentacao").glob("*.jpg"))
    if segs:
        L += ["", f"![segmentação](figs/segmentacao/{segs[len(segs) // 2].name})"]
    L += ["",
          "## 3. Evolução temporal e deslocamento aparente", "",
          f"- Trilha principal: {trk.get('main_track_observations')} observações "
          f"(cobertura {_f(100 * (trk.get('coverage') or 0), 0)}% dos quadros), {trk.get('gaps')} lacunas.",
          f"- Movimento de câmera estimado com sucesso em {_f(100 * (trk.get('camera_motion_ok_frac') or 0), 0)}% dos pares.",
          f"- Velocidade aparente média do centroide (estabilizado): Δu = {_f(trk.get('mean_du_px_s'), 1)} px/s, "
          f"Δv = {_f(trk.get('mean_dv_px_s'), 1)} px/s (v positivo = para baixo).",
          f"- Deslocamento líquido: {json.dumps({k: round(v, 1) if isinstance(v, float) else v for k, v in (trk.get('net_displacement') or {}).items()}, ensure_ascii=False)}",
          f"- Variabilidade: CV da área = {_f(trk.get('area_cv'))}, desvio-padrão da orientação = {_f(trk.get('orientation_std_deg'), 1)}°.",
          "", "![séries](figs/series_temporais.png)", "", "![trajetória](figs/trajetoria.png)", "",
          "## 4. Vento (ERA5 ou substituto) × deslocamento", ""]
    if wind.get("status") in ("pulado", "pendente"):
        L += [f"- {wind.get('motivo')}"]
    elif wind:
        c = wind.get("comparison", {})
        L += [f"- Produto: {wind.get('product')}; ponto de grade {wind.get('grid_point')}.",
              f"- Vento a 10 m: {_f(wind.get('wind_speed_ms'), 1)} m/s vindo de {_f(wind.get('wind_dir_from_deg'), 0)}° "
              f"(u = {_f(wind.get('u10_ms'))}, v = {_f(wind.get('v10_ms'))} m/s); T2m = {_f(wind.get('t2m_C'), 1)} °C.",
              f"- Azimute da câmera: {wind.get('camera_azimuth_deg') if wind.get('camera_azimuth_deg') is not None else 'desconhecido'}. Componente do vento para a direita da imagem: "
              f"{_f(c.get('wind_right_ms'))} m/s; ao longo da visada: {_f(c.get('wind_forward_ms'))} m/s.",
              f"- Concordância de sinal (Δu × vento): {_f(c.get('agreement'))} em {c.get('n_steps')} passos → **{c.get('status')}**.",
              "", "![vento](figs/vento_vs_deslocamento.png)"]
    L += ["", "## 5. Beer-Lambert e perfil gaussiano", ""]
    if bl:
        pl = bl.get("power_law") or {}
        L += [f"- {bl.get('good_fits_r2>0.5')} de {bl.get('profiles')} perfis transversais bem descritos por uma gaussiana "
              f"(R² mediano {_f(bl.get('median_profile_r2'))}).",
              f"- Ajuste σ(x) = a·x^b: a = {_f(pl.get('a'), 3)}, **b = {_f(pl.get('b'), 3)}** (R² log-log {_f(pl.get('r2_loglog'))}).",
              f"- Coeficiente de variação de ∫τ ds ao longo de x: {_f(bl.get('tau_integral_cv'))} (0 = conservação perfeita)."]
        if bl.get("truth"):
            L += [f"- Valor verdadeiro (sintético): a = {bl['truth']['a']}, b = {bl['truth']['b']}."]
        L += ["", "![sigma](figs/sigma_vs_x.png)"]
    sr = out / "superres_resumo.csv"
    if sr.exists():
        L += ["", "## 6. Super-resolução", "", pd.read_csv(sr).to_markdown(index=False), ""]
    L += ["", "## Limitações", "",
          "- Medidas aparentes em pixels; sem calibração da câmera não há conversão para metros nem m/s.",
          "- ERA5 tem resolução de 0,25° e 1 h; representa a média da célula, não o vento local da pluma.",
          "- Compatibilidade de direções é evidência de associação, não prova de causalidade.",
          "- τ obtido por Beer-Lambert é relativo (coeficiente de extinção desconhecido) e sensível ao fundo estimado.",
          ""]
    p = out / "relatorio.md"
    p.write_text("\n".join(L), encoding="utf-8")
    return p
