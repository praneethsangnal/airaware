"""Builds the training set from the silver layer. Used by the launcher Lambda (which then
starts a SageMaker built-in XGBoost job) and by the local trainer (same files, same format)."""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
import xgboost as xgb

from . import silver
from .config import (DEFAULT_HYPERPARAMS, HOLDOUT_DAYS, HORIZONS, MISSING_SENTINEL, VAL_DAYS)
from .features import FEATURE_COLUMNS, build_feature_table, make_supervised, time_split, to_matrix
from .model_io import tar_from_booster
from .storage import NotFound, Storage
from .timeutil import utc_now


@dataclass
class Dataset:
    train: pd.DataFrame
    val: pd.DataFrame
    holdout: pd.DataFrame


def load_stations(storage: Storage) -> pd.DataFrame:
    stations = pd.DataFrame(storage.get_json("config/stations.json")["stations"])
    return stations[["station_id", "city", "lat", "lon"]]


def get_hyperparams(storage: Storage) -> dict:
    """Defaults, overridden by config/hyperparams.json (written by scripts/tune_optuna.py)."""
    params = dict(DEFAULT_HYPERPARAMS)
    try:
        params.update(storage.get_json("config/hyperparams.json"))
    except NotFound:
        pass
    return params


def build_dataset(storage: Storage, val_days: int = VAL_DAYS,
                  holdout_days: int = HOLDOUT_DAYS) -> Dataset:
    readings = silver.read_range(storage, "readings")
    weather = silver.read_range(storage, "weather")
    table = build_feature_table(readings, weather, load_stations(storage))
    sup = make_supervised(table, HORIZONS, with_target=True)
    return Dataset(*time_split(sup, val_days, holdout_days))


def _csv_bytes(df: pd.DataFrame) -> bytes:
    """Built-in XGBoost CSV format: label first, no header, no missing values."""
    x = to_matrix(df)
    out = pd.concat([df["y"].reset_index(drop=True).astype("float32"), x.reset_index(drop=True)],
                    axis=1)
    return out.to_csv(header=False, index=False, float_format="%.6g").encode()


def write_training_artifacts(storage: Storage, run_id: str, ds: Dataset, hyperparams: dict) -> dict:
    base = f"training/{run_id}"
    keys = {
        "train": f"{base}/train/train.csv",
        "validation": f"{base}/validation/validation.csv",
        "holdout": f"{base}/holdout.parquet",
        "manifest": f"{base}/manifest.json",
    }
    storage.put_bytes(keys["train"], _csv_bytes(ds.train))
    storage.put_bytes(keys["validation"], _csv_bytes(ds.val))
    hold_cols = ["station_id", "city", "ts", "target_ts", "y_raw", "persistence", *FEATURE_COLUMNS]
    storage.put_parquet(keys["holdout"], ds.holdout[hold_cols])
    manifest = {
        "run_id": run_id,
        "created_at": utc_now().isoformat(),
        "feature_columns": FEATURE_COLUMNS,
        "missing_sentinel": MISSING_SENTINEL,
        "target_transform": "log1p_residual",
        "horizons": list(HORIZONS),
        "rows": {"train": len(ds.train), "validation": len(ds.val), "holdout": len(ds.holdout)},
        "trained_through": str(ds.train["target_ts"].max()),
        "holdout_start": str(ds.holdout["ts"].min()),
        "hyperparameters": hyperparams,
    }
    storage.put_json(keys["manifest"], manifest)
    return keys


def train_local(storage: Storage, run_id: str, ds: Dataset, hyperparams: dict) -> str:
    """Train with open-source XGBoost on the same data and write a SageMaker-shaped
    model.tar.gz. Returns its storage key."""
    p = dict(hyperparams)
    rounds = int(p.pop("num_round"))
    early = int(p.pop("early_stopping_rounds", 0)) or None
    p["tree_method"] = "hist"
    dtrain = xgb.DMatrix(to_matrix(ds.train).to_numpy(), label=ds.train["y"].to_numpy())
    dval = xgb.DMatrix(to_matrix(ds.val).to_numpy(), label=ds.val["y"].to_numpy())
    booster = xgb.train(p, dtrain, num_boost_round=rounds, evals=[(dval, "validation")],
                        early_stopping_rounds=early, verbose_eval=False)
    if early:
        booster = booster[: booster.best_iteration + 1]
    key = f"sagemaker-output/local-{run_id}/output/model.tar.gz"
    storage.put_bytes(key, tar_from_booster(booster))
    return key
