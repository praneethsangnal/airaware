"""End to end on synthetic data, with a local folder standing in for S3:
raw -> transform -> train -> evaluate/promote -> inference -> alert."""
import numpy as np
import pandas as pd
import pytest

from airaware import model_io, silver
from airaware.config import DEFAULT_HYPERPARAMS, HORIZONS
from airaware.evaluation import evaluate_and_promote
from airaware.features import to_matrix
from airaware.inference import run_inference
from airaware.model_io import tar_from_booster
from airaware.pipeline import run_transform
from airaware.synthetic import to_raw_openaq, to_raw_weather
from airaware.training import (build_dataset, train_local, write_training_artifacts)

from conftest import END

FAST = {**DEFAULT_HYPERPARAMS, "num_round": 120, "eta": 0.15, "early_stopping_rounds": 15}


@pytest.fixture
def populated(storage, synthetic):
    long_df, weather, stations = synthetic
    storage.put_json("config/stations.json", {"stations": stations})
    start = long_df["ts"].min().normalize()
    stats = []
    for day0 in pd.date_range(start, END, freq="5D"):
        day1 = min(day0 + pd.Timedelta(days=5), END)
        storage.put_json("raw/o.json", to_raw_openaq(long_df, stations, day0, day1))
        storage.put_json("raw/w.json", to_raw_weather(weather, day0, day1))
        stats.append(run_transform(storage, "raw/o.json", "raw/w.json", now=END))
    return storage, stats


def test_transform_writes_silver_and_quarantines_faults(populated):
    storage, stats = populated
    reasons = {}
    for s in stats:
        for k, v in s["quarantine_reasons"].items():
            reasons[k] = reasons.get(k, 0) + v
    assert {"negative_value", "out_of_range", "low_coverage"} <= set(reasons)
    assert sum(s["quarantined_rows"] for s in stats) == sum(reasons.values())
    assert any(k.startswith("quarantine/") for k in storage.list_keys("quarantine/"))
    readings = silver.read_range(storage, "readings")
    assert not readings.duplicated(["station_id", "ts"]).any()
    # an hour can keep pm10 while its pm25 was quarantined, so NaN is legitimate here
    assert readings["pm25"].dropna().between(0, 1000).all()
    assert readings["pm10"].dropna().between(0, 2000).all()


def test_transform_is_idempotent(populated, synthetic):
    storage, _ = populated
    before = silver.read_range(storage, "readings")
    long_df, weather, stations = synthetic
    storage.put_json("raw/o.json", to_raw_openaq(long_df, stations, END - pd.Timedelta(days=2), END))
    storage.put_json("raw/w.json", to_raw_weather(weather, END - pd.Timedelta(days=2), END))
    run_transform(storage, "raw/o.json", "raw/w.json", now=END)
    after = silver.read_range(storage, "readings")
    assert len(after) == len(before)


def test_train_promote_infer_and_alert(populated):
    storage, _ = populated
    ds = build_dataset(storage)
    assert len(ds.train) > 5000 and len(ds.val) and len(ds.holdout)

    keys = write_training_artifacts(storage, "run1", ds, FAST)
    first_line = storage.get_bytes(keys["train"]).splitlines()[0].decode().split(",")
    assert len(first_line) == 1 + len(ds.train.columns.intersection(
        pd.Index(storage.get_json(keys["manifest"])["feature_columns"])))  # label + features, no header
    assert "nan" not in storage.get_bytes(keys["train"]).decode().lower()

    tar_key = train_local(storage, "run1", ds, FAST)
    result = evaluate_and_promote(storage, "run1", storage.get_bytes(tar_key))
    assert result["promoted"], result["reasons_not_promoted"]
    assert result["candidate"]["mae"] < result["persistence_baseline"]["mae"]
    assert storage.get_json("models/current.json")["version"] == "run1"

    sent = []
    out = run_inference(storage, as_of=END, threshold=1.0, notify_fn=lambda s, m: sent.append((s, m)))
    assert out["status"] == "ok" and out["model_version"] == "run1"
    preds = storage.get_parquet("predictions/latest.parquet")
    assert set(preds["horizon"]) == set(HORIZONS)
    assert (preds["target_ts"] - preds["issued_at"]).dt.total_seconds().div(3600).eq(preds["horizon"]).all()
    assert preds["yhat"].ge(0).all() and preds["station_id"].nunique() == 12
    assert len(sent) == 1 and out["alerts"]

    again = run_inference(storage, as_of=END, threshold=1.0, notify_fn=lambda s, m: sent.append((s, m)))
    assert again["alerts"] == [] and len(sent) == 1  # cooldown suppresses repeat alerts


def test_worse_candidate_is_not_promoted(populated):
    storage, _ = populated
    ds = build_dataset(storage)
    write_training_artifacts(storage, "good", ds, FAST)
    evaluate_and_promote(storage, "good", storage.get_bytes(train_local(storage, "good", ds, FAST)))

    shuffled = ds.__class__(ds.train.assign(y=np.random.default_rng(0).permutation(ds.train["y"])),
                            ds.val.assign(y=np.random.default_rng(1).permutation(ds.val["y"])),
                            ds.holdout)
    write_training_artifacts(storage, "bad", ds, FAST)
    result = evaluate_and_promote(storage, "bad", storage.get_bytes(train_local(storage, "bad", shuffled, FAST)))
    assert not result["promoted"] and result["reasons_not_promoted"]
    assert storage.get_json("models/current.json")["version"] == "good"
    assert storage.exists("evaluations/bad.json") and not storage.exists("models/bad/xgboost-model")


def test_inference_without_a_model_is_a_clean_noop(populated):
    storage, _ = populated
    assert run_inference(storage, as_of=END)["status"] == "no_model"


def test_model_tar_roundtrip(populated):
    import xgboost as xgb
    storage, _ = populated
    ds = build_dataset(storage)
    key = train_local(storage, "rt", ds, FAST)
    booster, raw = model_io.booster_from_tar(storage.get_bytes(key))
    again, _ = model_io.booster_from_tar(tar_from_booster(booster))
    x = xgb.DMatrix(to_matrix(ds.holdout.head(50)).to_numpy())
    assert np.allclose(booster.predict(x), again.predict(x))
    assert len(raw) > 0
