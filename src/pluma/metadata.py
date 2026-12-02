"""Metadados geográficos e temporais do vídeo (seções 3.1 e 3.2 do guia).

Os horários são informados no fuso local (IANA) e convertidos para UTC.
O instante de cada quadro é ``t_utc = inicio_utc + indice_quadro / fps``.
"""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from zoneinfo import ZoneInfo

import yaml

from .config import resolve


@dataclass
class VideoMeta:
    raw: dict

    @classmethod
    def load(cls, path) -> "VideoMeta":
        with open(resolve(path), encoding="utf-8") as f:
            return cls(yaml.safe_load(f) or {})

    # ----------------------------------------------------------------- campos
    @property
    def video_id(self) -> str:
        return str(self.raw.get("video_id", "video"))

    @property
    def lat(self):
        return self.raw.get("location", {}).get("lat")

    @property
    def lon(self):
        return self.raw.get("location", {}).get("lon")

    @property
    def timezone(self) -> str:
        return self.raw.get("recording", {}).get("timezone") or "UTC"

    @property
    def azimuth_deg(self):
        return self.raw.get("camera", {}).get("azimuth_deg")

    @property
    def start_utc(self) -> dt.datetime | None:
        s = self.raw.get("recording", {}).get("start_local")
        if not s:
            return None
        t = dt.datetime.fromisoformat(str(s))
        if t.tzinfo is None:
            t = t.replace(tzinfo=ZoneInfo(self.timezone))
        return t.astimezone(dt.timezone.utc)

    def frame_time_utc(self, frame_idx: int, fps: float) -> dt.datetime | None:
        start = self.start_utc
        if start is None:
            return None
        return start + dt.timedelta(seconds=frame_idx / fps)

    # ------------------------------------------------------------- validação
    def missing(self) -> list[str]:
        """Lista campos obrigatórios (local, data, hora) ausentes ou marcados TODO."""
        req = {
            "recording.start_local": self.raw.get("recording", {}).get("start_local"),
            "recording.timezone": self.raw.get("recording", {}).get("timezone"),
            "location.lat": self.lat,
            "location.lon": self.lon,
        }
        out = [k for k, v in req.items() if v in (None, "", "TODO")]
        out += [f"{k} (TODO)" for k in _find_todos(self.raw)]
        return sorted(set(out))

    def has_space_time(self) -> bool:
        return self.start_utc is not None and self.lat is not None and self.lon is not None


def _find_todos(d, prefix="") -> list[str]:
    out = []
    if isinstance(d, dict):
        for k, v in d.items():
            out += _find_todos(v, f"{prefix}{k}.")
    elif isinstance(d, str) and d.strip().upper() == "TODO":
        out.append(prefix.rstrip("."))
    return out
