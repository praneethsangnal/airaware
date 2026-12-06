"""Feature engineering shared by training AND inference (one code path, so the model
never sees features computed differently at serving time).

Every feature at issue time `ts` only uses data at or before `ts`; the target is the
observed PM2.5 at `ts + horizon`. One stacked dataset covers all horizons, with
`horizon` as an input feature.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import (CITY_INDEX, DIWALI_DATES, HORIZONS, IST_OFFSET_HOURS, MAX_FFILL_HOURS,
                     MISSING_SENTINEL, WEATHER_VARS)

LAGS = (1, 2, 3, 6, 12, 24, 48)
ROLL_WINDOWS = (6, 24, 72)

WEATHER_FEATURES = [
    "temperature_2m", "relative_humidity_2m", "wind_speed_10m", "wind_dir_sin", "wind_dir_cos",
    "precipitation", "surface_pressure", "wind_speed_mean_6h", "pressure_change_3h",
    "precip_sum_24h",
]
BASE_FEATURES = (
    ["pm25_lag_0"] + [f"pm25_lag_{k}" for k in LAGS]
    + ["pm10_lag_0", "pm10_lag_24"]
    + [f"pm25_mean_{w}h" for w in ROLL_WINDOWS] + [f"pm25_std_{w}h" for w in ROLL_WINDOWS]
    + ["pm25_max_24h", "pm25_diff_1h", "pm25_diff_24h", "missing_6h"]
    + ["city_pm25_now", "city_pm25_dev"]
    + WEATHER_FEATURES
    + ["lat", "lon", "city_idx"]
    + ["hour_sin", "hour_cos", "dow", "month", "is_weekend",
       "near_diwali", "burning_season", "winter"]
)
HORIZON_FEATURES = ["horizon", "target_hour_sin", "target_hour_cos"]
FEATURE_COLUMNS = BASE_FEATURES + HORIZON_FEATURES


def _calendar(local: pd.Series) -> dict[str, np.ndarray]:
    days = local.to_numpy().astype("datetime64[D]")
    diwali = np.array(DIWALI_DATES, dtype="datetime64[D]")
    gap = np.abs((days[:, None] - diwali[None, :]).astype("int64")).min(axis=1)
    month, day = local.dt.month.to_numpy(), local.dt.day.to_numpy()
    return {
        "dow": local.dt.dayofweek.to_numpy(),
        "month": month,
        "is_weekend": (local.dt.dayofweek.to_numpy() >= 5).astype(float),
        "near_diwali": (gap <= 3).astype(float),
        "burning_season": (((month == 10) & (day >= 15)) | (month == 11)).astype(float),
        "winter": np.isin(month, (11, 12, 1, 2)).astype(float),
    }


def _station_frame(g: pd.DataFrame, meta: pd.Series, weather_city, end_ts) -> pd.DataFrame | None:
    g = g.sort_values("ts").drop_duplicates("ts", keep="last").set_index("ts")
    last = end_ts if end_ts is not None else g.index.max()
    if last < g.index.min():
        return None
    idx = pd.date_range(g.index.min(), last, freq="h")
    g = g.reindex(idx)

    obs25 = g["pm25"].astype("float64")
    pm25 = obs25.ffill(limit=MAX_FFILL_HOURS)  # short gaps only; longer gaps stay missing
    pm10 = g["pm10"].astype("float64").ffill(limit=MAX_FFILL_HOURS)

    out = pd.DataFrame(index=idx)
    out["pm25_obs"] = obs25  # un-imputed; used for targets so we never train on filled values
    out["pm25_lag_0"] = pm25
    for k in LAGS:
        out[f"pm25_lag_{k}"] = pm25.shift(k)
    out["pm10_lag_0"] = pm10
    out["pm10_lag_24"] = pm10.shift(24)
    for w in ROLL_WINDOWS:
        roll = pm25.rolling(w, min_periods=max(2, w // 2))
        out[f"pm25_mean_{w}h"] = roll.mean()
        out[f"pm25_std_{w}h"] = roll.std()
    out["pm25_max_24h"] = pm25.rolling(24, min_periods=12).max()
    out["pm25_diff_1h"] = pm25 - pm25.shift(1)
    out["pm25_diff_24h"] = pm25 - pm25.shift(24)
    out["missing_6h"] = obs25.isna().astype(float).rolling(6, min_periods=1).sum()

    if weather_city is not None and len(weather_city):
        w = (weather_city.drop_duplicates("ts", keep="last").set_index("ts")[list(WEATHER_VARS)]
             .reindex(idx).ffill(limit=MAX_FFILL_HOURS))
    else:
        w = pd.DataFrame(np.nan, index=idx, columns=list(WEATHER_VARS))
    for v in ("temperature_2m", "relative_humidity_2m", "wind_speed_10m",
              "precipitation", "surface_pressure"):
        out[v] = w[v]
    rad = np.deg2rad(w["wind_direction_10m"])
    out["wind_dir_sin"], out["wind_dir_cos"] = np.sin(rad), np.cos(rad)
    out["wind_speed_mean_6h"] = w["wind_speed_10m"].rolling(6, min_periods=3).mean()
    out["pressure_change_3h"] = w["surface_pressure"] - w["surface_pressure"].shift(3)
    out["precip_sum_24h"] = w["precipitation"].rolling(24, min_periods=12).sum()

    out["station_id"], out["city"] = meta["station_id"], meta["city"]
    out["lat"], out["lon"] = float(meta["lat"]), float(meta["lon"])
    out["city_idx"] = float(CITY_INDEX.get(meta["city"], -1))
    return out


def build_feature_table(readings: pd.DataFrame, weather: pd.DataFrame,
                        stations: pd.DataFrame, end_ts=None) -> pd.DataFrame:
    """One row per station-hour on a complete hourly grid. end_ts caps the grid (inference
    passes the last complete hour, so nothing after it can leak in)."""
    end_ts = pd.Timestamp(end_ts) if end_ts is not None else None
    meta = stations.set_index("station_id", drop=False)
    wx = {c: g for c, g in weather.groupby("city")} if len(weather) else {}
    frames = []
    for sid, g in readings[readings["station_id"].isin(meta.index)].groupby("station_id"):
        f = _station_frame(g, meta.loc[sid], wx.get(meta.loc[sid, "city"]), end_ts)
        if f is not None:
            frames.append(f)
    if not frames:
        return pd.DataFrame(columns=["ts", "station_id", "city", "pm25_obs"] + BASE_FEATURES)
    table = pd.concat(frames)
    table.index.name = "ts"
    table = table.reset_index()

    table["city_pm25_now"] = table.groupby(["city", "ts"])["pm25_lag_0"].transform("mean")
    table["city_pm25_dev"] = table["pm25_lag_0"] - table["city_pm25_now"]

    local = table["ts"] + pd.Timedelta(hours=IST_OFFSET_HOURS)
    hour = local.dt.hour
    table["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    table["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    for name, values in _calendar(local).items():
        table[name] = values
    return table.sort_values(["station_id", "ts"]).reset_index(drop=True)


def make_supervised(table: pd.DataFrame, horizons=HORIZONS, with_target: bool = True) -> pd.DataFrame:
    """Stack one copy of the table per horizon. With targets: y_raw (observed PM2.5 at
    ts+h) and y = log1p(y_raw). Rows without a usable current PM2.5 (or target) are dropped."""
    parts = []
    for h in horizons:
        d = table.copy()
        d["horizon"] = float(h)
        target_local = d["ts"] + pd.Timedelta(hours=h + IST_OFFSET_HOURS)
        d["target_hour_sin"] = np.sin(2 * np.pi * target_local.dt.hour / 24)
        d["target_hour_cos"] = np.cos(2 * np.pi * target_local.dt.hour / 24)
        d["target_ts"] = d["ts"] + pd.Timedelta(hours=h)
        if with_target:
            # grid is complete & hourly per station, so shift(-h) == value at ts + h
            d["y_raw"] = d.groupby("station_id")["pm25_obs"].shift(-h)
        parts.append(d)
    sup = pd.concat(parts, ignore_index=True)
    sup = sup[sup["pm25_lag_0"].notna()]
    if with_target:
        sup = sup[sup["y_raw"].notna()].copy()
        # Predict the log-change from the current reading (not the level): the model then only
        # has to learn what moves PM2.5, instead of rediscovering "it stays near now".
        sup["y"] = np.log1p(sup["y_raw"]) - np.log1p(sup["pm25_lag_0"])
        sup["persistence"] = sup["pm25_lag_0"]  # baseline: "it will stay as it is now"
    return sup.reset_index(drop=True)


def time_split(sup: pd.DataFrame, val_days: int, holdout_days: int):
    """Chronological split with purging: a training row's *target* must be earlier than the
    validation window, and a validation row's target earlier than the holdout window, so no
    label information crosses a boundary."""
    t_max = sup["target_ts"].max()
    hold_start = t_max - pd.Timedelta(days=holdout_days)
    val_start = hold_start - pd.Timedelta(days=val_days)
    train = sup[sup["target_ts"] < val_start]
    val = sup[(sup["ts"] >= val_start) & (sup["target_ts"] < hold_start)]
    hold = sup[sup["ts"] >= hold_start]
    return train.reset_index(drop=True), val.reset_index(drop=True), hold.reset_index(drop=True)


def to_matrix(df: pd.DataFrame, columns=FEATURE_COLUMNS) -> pd.DataFrame:
    """Model input: float32, no NaN/inf (replaced by MISSING_SENTINEL)."""
    x = df[list(columns)].astype("float64").replace([np.inf, -np.inf], np.nan)
    return x.fillna(MISSING_SENTINEL).astype("float32")
