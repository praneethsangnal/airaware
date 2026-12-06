import numpy as np
import pandas as pd

from airaware.cleaning import clean_readings
from airaware.config import HORIZONS, MISSING_SENTINEL
from airaware.features import (BASE_FEATURES, FEATURE_COLUMNS, build_feature_table, make_supervised,
                               time_split, to_matrix)
from airaware.openmeteo import clean_weather

from conftest import END


def _prepared(synthetic):
    long_df, weather, stations = synthetic
    readings, _ = clean_readings(long_df, now=END)
    weather, _ = clean_weather(weather)
    return readings, weather, pd.DataFrame(stations)[["station_id", "city", "lat", "lon"]]


def test_features_never_use_the_future(synthetic):
    readings, weather, stations = _prepared(synthetic)
    cutoff = END - pd.Timedelta(days=10)
    base = build_feature_table(readings, weather, stations)

    r2, w2 = readings.copy(), weather.copy()
    r2.loc[r2["ts"] > cutoff, ["pm25", "pm10"]] *= 10
    w2.loc[w2["ts"] > cutoff, "wind_speed_10m"] += 50
    altered = build_feature_table(r2, w2, stations)

    a = base[base["ts"] <= cutoff].reset_index(drop=True)
    b = altered[altered["ts"] <= cutoff].reset_index(drop=True)
    pd.testing.assert_frame_equal(a[BASE_FEATURES + ["pm25_obs"]], b[BASE_FEATURES + ["pm25_obs"]])


def test_target_is_observed_value_h_hours_later(synthetic):
    readings, weather, stations = _prepared(synthetic)
    table = build_feature_table(readings, weather, stations)
    sup = make_supervised(table, HORIZONS, with_target=True)
    obs = table.set_index(["station_id", "ts"])["pm25_obs"]
    sample = sup.sample(200, random_state=1)
    for r in sample.itertuples():
        assert obs.loc[(r.station_id, r.target_ts)] == r.y_raw
    assert np.allclose(sample["y"], np.log1p(sample["y_raw"]) - np.log1p(sample["pm25_lag_0"]))


def test_split_is_chronological_and_purged(synthetic):
    readings, weather, stations = _prepared(synthetic)
    sup = make_supervised(build_feature_table(readings, weather, stations), HORIZONS)
    train, val, hold = time_split(sup, val_days=5, holdout_days=7)
    assert len(train) and len(val) and len(hold)
    assert train["target_ts"].max() < val["ts"].min()   # no label crosses into validation
    assert val["target_ts"].max() < hold["ts"].min()    # ...or into the holdout
    assert set(train["horizon"]) == set(float(h) for h in HORIZONS)


def test_to_matrix_has_no_nan_and_fixed_columns(synthetic):
    readings, weather, stations = _prepared(synthetic)
    sup = make_supervised(build_feature_table(readings, weather, stations), HORIZONS)
    x = to_matrix(sup)
    assert list(x.columns) == FEATURE_COLUMNS
    assert not x.isna().any().any()
    assert (x == MISSING_SENTINEL).any().any()  # early rows lack 48h of history


def test_inference_rows_without_targets(synthetic):
    readings, weather, stations = _prepared(synthetic)
    issue = END - pd.Timedelta(hours=1)
    table = build_feature_table(readings, weather, stations, end_ts=issue)
    assert table["ts"].max() == issue
    sup = make_supervised(table[table["ts"] == issue], HORIZONS, with_target=False)
    assert "y_raw" not in sup and set(sup["horizon"]) <= set(float(h) for h in HORIZONS)
