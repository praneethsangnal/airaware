import pandas as pd

from airaware.cleaning import clean_readings
from airaware.config import MIN_COMPLETENESS_PCT


def _row(param="pm25", value=50.0, ts="2026-11-01 10:00", cov=100.0, station="s1"):
    return {"station_id": station, "city": "Delhi", "parameter": param, "ts": pd.Timestamp(ts),
            "value": value, "completeness_pct": cov}


NOW = pd.Timestamp("2026-11-02")


def test_good_rows_pivot_to_wide():
    long = pd.DataFrame([_row("pm25", 50), _row("pm10", 90)])
    clean, quarantine = clean_readings(long, now=NOW)
    assert quarantine.empty
    assert clean.loc[0, ["pm25", "pm10"]].tolist() == [50.0, 90.0]


def test_each_rule_quarantines_with_a_reason():
    long = pd.DataFrame([
        _row(value=-3.0, ts="2026-11-01 01:00"),
        _row(value=5000.0, ts="2026-11-01 02:00"),
        _row(value=None, ts="2026-11-01 03:00"),
        _row(cov=MIN_COMPLETENESS_PCT - 1, ts="2026-11-01 04:00"),
        _row(ts="2026-12-25 00:00"),
        _row(param="o3", ts="2026-11-01 05:00"),
        _row(value=40.0, ts="2026-11-01 06:00"),
    ])
    clean, quarantine = clean_readings(long, now=NOW)
    assert len(clean) == 1
    assert set(quarantine["reason"]) == {"negative_value", "out_of_range", "null_value",
                                         "low_coverage", "future_timestamp", "unknown_parameter"}


def test_duplicates_keep_latest_and_pm10_may_be_missing():
    long = pd.DataFrame([_row(value=10.0), _row(value=20.0)])
    clean, _ = clean_readings(long, now=NOW)
    assert len(clean) == 1 and clean.loc[0, "pm25"] == 20.0
    assert clean["pm10"].isna().all()


def test_all_bad_input_returns_empty_clean_frame():
    clean, quarantine = clean_readings(pd.DataFrame([_row(value=-1.0)]), now=NOW)
    assert clean.empty and list(clean.columns) == ["station_id", "city", "ts", "pm25", "pm10"]
    assert len(quarantine) == 1
