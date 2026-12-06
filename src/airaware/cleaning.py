"""Validation and cleaning of raw sensor readings.

Bad rows are never dropped silently: they go to a quarantine frame with a reason so the
transform Lambda can write them to S3 and report the quarantine rate.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pandera.pandas as pa

from .config import LIMITS, MIN_COMPLETENESS_PCT, PARAMETERS
from .timeutil import utc_now

READINGS_SCHEMA = pa.DataFrameSchema(
    {
        "station_id": pa.Column(str),
        "city": pa.Column(str),
        "ts": pa.Column("datetime64[ns]"),
        "pm25": pa.Column(float, pa.Check.in_range(*LIMITS["pm25"]), nullable=True),
        "pm10": pa.Column(float, pa.Check.in_range(*LIMITS["pm10"]), nullable=True),
    },
    unique=["station_id", "ts"],
    strict=True,
    coerce=True,
)


def empty_readings() -> pd.DataFrame:
    return pd.DataFrame({
        "station_id": pd.Series(dtype="str"),
        "city": pd.Series(dtype="str"),
        "ts": pd.Series(dtype="datetime64[ns]"),
        "pm25": pd.Series(dtype="float64"),
        "pm10": pd.Series(dtype="float64"),
    })


def clean_readings(long_df: pd.DataFrame, now=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Long rows (station_id, city, parameter, ts, value, completeness_pct) ->
    (clean wide frame, quarantine frame)."""
    now = pd.Timestamp(now) if now is not None else utc_now()
    df = long_df.copy()
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df["completeness_pct"] = pd.to_numeric(df["completeness_pct"], errors="coerce")

    reason = pd.Series("", index=df.index, dtype="object")

    def mark(mask, label):
        reason[mask & (reason == "")] = label

    mark(~df["parameter"].isin(PARAMETERS), "unknown_parameter")
    mark(df["value"].isna(), "null_value")
    for param, (lo, hi) in LIMITS.items():
        is_p = df["parameter"] == param
        mark(is_p & (df["value"] < lo), "negative_value")
        mark(is_p & (df["value"] > hi), "out_of_range")
    mark(df["completeness_pct"].notna() & (df["completeness_pct"] < MIN_COMPLETENESS_PCT),
         "low_coverage")
    mark(df["ts"] > now + pd.Timedelta(hours=1), "future_timestamp")

    bad = reason != ""
    quarantine = df[bad].assign(reason=reason[bad]).reset_index(drop=True)
    good = df[~bad].drop_duplicates(["station_id", "parameter", "ts"], keep="last")
    if good.empty:
        return empty_readings(), quarantine

    wide = good.pivot_table(index=["station_id", "city", "ts"], columns="parameter",
                            values="value", aggfunc="last").reset_index()
    wide.columns.name = None
    for p in PARAMETERS:
        if p not in wide:
            wide[p] = np.nan
    wide = wide[["station_id", "city", "ts", "pm25", "pm10"]]
    wide["ts"] = wide["ts"].astype("datetime64[ns]")
    wide = wide.sort_values(["station_id", "ts"]).reset_index(drop=True)
    return READINGS_SCHEMA.validate(wide), quarantine
