"""Time helpers. All timestamps in this project are naive UTC (datetime64[ns])."""
from __future__ import annotations

from datetime import datetime, timezone

import pandas as pd


def utc_now() -> pd.Timestamp:
    return pd.Timestamp(datetime.now(timezone.utc).replace(tzinfo=None))


def floor_hour(value) -> pd.Timestamp:
    return to_naive_utc(value).floor("h")


def to_naive_utc(value) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    if ts.tzinfo is not None:
        ts = ts.tz_convert("UTC").tz_localize(None)
    return ts


def iso(value) -> str:
    return to_naive_utc(value).strftime("%Y-%m-%dT%H:%M:%SZ")
