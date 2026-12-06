"""Silver layer: clean data as one Parquet file per day, merged idempotently.

    silver/readings/dt=2026-12-06.parquet   (station_id, city, ts, pm25, pm10)
    silver/weather/dt=2026-12-06.parquet    (city, ts, weather vars)
"""
from __future__ import annotations

import pandas as pd

from .cleaning import empty_readings
from .openmeteo import empty_weather
from .storage import NotFound, Storage

KEYS = {"readings": ["station_id", "ts"], "weather": ["city", "ts"]}


def _key(kind: str, day) -> str:
    return f"silver/{kind}/dt={pd.Timestamp(day):%Y-%m-%d}.parquet"


def _empty(kind: str) -> pd.DataFrame:
    return empty_readings() if kind == "readings" else empty_weather()


def merge_write(storage: Storage, kind: str, df: pd.DataFrame) -> int:
    """Merge df into the daily partitions it touches (new rows win). Returns rows written."""
    if df.empty:
        return 0
    keys = KEYS[kind]
    df = df.copy()
    df["_day"] = df["ts"].dt.normalize()
    written = 0
    for day, part in df.groupby("_day"):
        part = part.drop(columns="_day")
        try:
            existing = storage.get_parquet(_key(kind, day))
            existing["ts"] = existing["ts"].astype("datetime64[ns]")
            part = pd.concat([existing, part], ignore_index=True)
        except NotFound:
            pass
        part = part.drop_duplicates(keys, keep="last").sort_values(keys).reset_index(drop=True)
        storage.put_parquet(_key(kind, day), part)
        written += len(part)
    return written


def read_range(storage: Storage, kind: str, start=None, end=None) -> pd.DataFrame:
    """Read every daily partition overlapping [start, end] (dates; None = unbounded)."""
    start_d = pd.Timestamp(start).normalize() if start is not None else None
    end_d = pd.Timestamp(end).normalize() if end is not None else None
    frames = []
    for key in storage.list_keys(f"silver/{kind}/"):
        day = pd.Timestamp(key.rsplit("dt=", 1)[1].removesuffix(".parquet"))
        if (start_d is not None and day < start_d) or (end_d is not None and day > end_d):
            continue
        frames.append(storage.get_parquet(key))
    if not frames:
        return _empty(kind)
    out = pd.concat(frames, ignore_index=True)
    out["ts"] = out["ts"].astype("datetime64[ns]")
    if start is not None:
        out = out[out["ts"] >= pd.Timestamp(start)]
    if end is not None:
        out = out[out["ts"] <= pd.Timestamp(end)]
    return out.reset_index(drop=True)
