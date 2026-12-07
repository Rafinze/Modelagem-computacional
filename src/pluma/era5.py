"""Obtenção e associação de dados ERA5 (seção 9 do guia).

Produto: ERA5 hourly data on single levels (reanalysis-era5-single-levels),
Copernicus Climate Change Service. Resolução: 0,25° x 0,25° (~28 km), horária.
Variáveis: u10, v10 (vento a 10 m, m/s) e t2m (temperatura a 2 m, K).

Fontes suportadas:
  cds         API oficial (pacote ``cdsapi``; exige conta e ~/.cdsapirc)
  open-meteo  mesmo produto ERA5 servido pela Open-Meteo (sem chave). Retorna a
              célula de grade mais próxima e velocidade/direção a 10 m, que são
              convertidas para u, v.
  open-meteo-ifs  SUBSTITUTO do ERA5 para datas recentes: o ERA5 é publicado com cerca de 5 dias
              de atraso. Usa o ECMWF IFS 0,25° do mesmo dia e hora (modelo operacional do
              ECMWF, o mesmo sistema que gera o ERA5, na mesma grade de 0,25°), servido pela
              API de previsões históricas da Open-Meteo. Não é reanálise: é a análise e a
              previsão curta operacionais. Troque por ``open-meteo`` quando o ERA5 sair.
  file        NetCDF já baixado

Associação: cada quadro recebe o valor do ponto de grade mais próximo
(``nearest``) ou interpolado bilinearmente (``bilinear``), e no tempo o valor
mais próximo ou interpolado linearmente entre as horas (``linear``).

IMPORTANTE: 0,25° é muito mais grosseiro que a cena da câmera; o valor
representa a média na célula e pode não descrever o vento local da pluma.
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from .wind import speed_dir_to_uv, uv_to_speed_dir

OPEN_METEO_URL = "https://archive-api.open-meteo.com/v1/archive"
OPEN_METEO_HIST_FORECAST_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"


# ------------------------------------------------------------------ download
def fetch_open_meteo(lat: float, lon: float, start: dt.datetime, end: dt.datetime,
                     cache: Path | None = None, model: str = "era5") -> xr.Dataset:
    """``model="era5"`` usa o arquivo de reanálise; outro modelo (ex. ``ecmwf_ifs025``) usa a
    API de previsões históricas, disponível desde o próprio dia."""
    import requests

    params = {
        "latitude": round(lat, 4), "longitude": round(lon, 4),
        "start_date": start.date().isoformat(), "end_date": end.date().isoformat(),
        "hourly": "wind_speed_10m,wind_direction_10m,temperature_2m,relative_humidity_2m",
        "models": model, "wind_speed_unit": "ms", "timezone": "GMT",
    }
    url = OPEN_METEO_URL if model == "era5" else OPEN_METEO_HIST_FORECAST_URL
    r = requests.get(url, params=params, timeout=60)
    r.raise_for_status()
    js = r.json()
    if cache:
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        Path(cache).write_text(json.dumps(js, indent=1))
    return open_meteo_to_dataset(js, model)


_SOURCE_NAMES = {
    "era5": "ERA5 (Open-Meteo archive API, model=era5)",
    "ecmwf_ifs025": "ECMWF IFS 0,25° operacional (Open-Meteo historical forecast API), "
                    "substituto do ERA5 ainda não publicado",
}


def open_meteo_to_dataset(js: dict, model: str = "era5") -> xr.Dataset:
    h = js["hourly"]
    t = pd.to_datetime(h["time"])  # GMT
    u, v = speed_dir_to_uv(h["wind_speed_10m"], h["wind_direction_10m"])
    ds = xr.Dataset(
        {
            "u10": ("time", np.asarray(u, float)),
            "v10": ("time", np.asarray(v, float)),
            "t2m": ("time", np.asarray(h["temperature_2m"], float) + 273.15),
            "r2": ("time", np.asarray(h.get("relative_humidity_2m", [np.nan] * len(t)), float)),
        },
        coords={"time": t.values},
        attrs={"source": _SOURCE_NAMES.get(model, f"Open-Meteo, model={model}"),
               "grid_latitude": js.get("latitude"), "grid_longitude": js.get("longitude"),
               "note": "ponto de grade mais próximo retornado pela API"},
    )
    return ds


def cds_request(lat: float, lon: float, start: dt.datetime, end: dt.datetime,
                target: Path, margin_deg: float = 0.5) -> dict:
    """Baixa u10, v10, t2m em uma caixa ao redor do ponto (requer cdsapi + chave)."""
    days = pd.date_range(start.date(), end.date(), freq="D")
    req = {
        "product_type": ["reanalysis"],
        "variable": ["10m_u_component_of_wind", "10m_v_component_of_wind", "2m_temperature"],
        "year": sorted({f"{d.year}" for d in days}),
        "month": sorted({f"{d.month:02d}" for d in days}),
        "day": sorted({f"{d.day:02d}" for d in days}),
        "time": [f"{h:02d}:00" for h in range(24)],
        "area": [lat + margin_deg, lon - margin_deg, lat - margin_deg, lon + margin_deg],
        "data_format": "netcdf",
        "download_format": "unarchived",
    }
    import cdsapi

    Path(target).parent.mkdir(parents=True, exist_ok=True)
    cdsapi.Client().retrieve("reanalysis-era5-single-levels", req, str(target))
    return req


def read_netcdf(path) -> xr.Dataset:
    """Lê NetCDF do ERA5. Usa h5netcdf (aceita caminhos com acento no Windows);
    se falhar (NetCDF3 clássico), lê os bytes em memória com o motor scipy."""
    try:
        ds = xr.open_dataset(path, engine="h5netcdf").load()
    except Exception:
        import io

        ds = xr.open_dataset(io.BytesIO(Path(path).read_bytes()), engine="scipy").load()
    ren = {}
    if "valid_time" in ds.dims or "valid_time" in ds.coords:
        ren["valid_time"] = "time"
    if "latitude" in ds.coords:
        ren["latitude"] = "lat"
    if "longitude" in ds.coords:
        ren["longitude"] = "lon"
    return ds.rename(ren)


# --------------------------------------------------------------- associação
def sample(ds: xr.Dataset, lat: float, lon: float, times_utc: list,
           spatial: str = "nearest", temporal: str = "linear") -> pd.DataFrame:
    """Valores do ERA5 para cada instante (UTC) no ponto (lat, lon)."""
    pt = ds
    if "lat" in ds.dims and "lon" in ds.dims:
        if spatial == "bilinear":
            pt = ds.interp(lat=lat, lon=lon)
        else:
            pt = ds.sel(lat=lat, lon=lon, method="nearest")
    t = pd.to_datetime([pd.Timestamp(x).tz_convert("UTC").tz_localize(None)
                        if pd.Timestamp(x).tzinfo else pd.Timestamp(x) for x in times_utc])
    if temporal == "linear":
        s = pt.interp(time=t.values)
    else:
        s = pt.sel(time=t.values, method="nearest")
    df = pd.DataFrame({"t_utc": t})
    for var in ["u10", "v10", "t2m", "r2"]:
        if var in s:
            df[var] = np.asarray(s[var].values, float).reshape(-1)
    if "u10" in df and "v10" in df:
        sp, d = uv_to_speed_dir(df.u10, df.v10)
        df["wind_speed_ms"], df["wind_dir_from_deg"] = sp, d
    if "t2m" in df:
        df["t2m_C"] = df.t2m - 273.15
    df.attrs["grid_point"] = {k: float(pt[k]) for k in ("lat", "lon") if k in pt.coords}
    return df


def load_for_video(cfg: dict, lat: float, lon: float, t0: dt.datetime, t1: dt.datetime,
                   out_dir: Path) -> xr.Dataset:
    src = cfg["era5"]["source"]
    if src in ("open-meteo", "open-meteo-ifs"):
        model = "era5" if src == "open-meteo" else "ecmwf_ifs025"
        return fetch_open_meteo(lat, lon, t0 - dt.timedelta(hours=1), t1 + dt.timedelta(hours=1),
                                cache=out_dir / f"vento_open_meteo_{model}.json", model=model)
    from .config import resolve

    path = resolve(cfg["era5"]["netcdf_path"])
    if src == "cds" and not path.exists():
        cds_request(lat, lon, t0, t1, path)
    return read_netcdf(path)
