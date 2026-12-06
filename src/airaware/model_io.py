"""Model registry on S3 (or a local folder).

    models/current.json                    <- pointer to the live model
    models/<run_id>/xgboost-model          <- booster file
    models/<run_id>/manifest.json          <- feature list, sentinel, target transform...
    models/<run_id>/metrics.json

Rolling back = editing current.json to point at an older run.
"""
from __future__ import annotations

import io
import tarfile
from dataclasses import dataclass

import numpy as np
import pandas as pd
import xgboost as xgb

from .storage import NotFound, Storage

MODEL_FILE = "xgboost-model"  # file name inside SageMaker's model.tar.gz


@dataclass
class ModelBundle:
    version: str
    booster: xgb.Booster
    manifest: dict


_CACHE: dict[str, ModelBundle] = {}


def booster_from_bytes(raw: bytes) -> xgb.Booster:
    booster = xgb.Booster()
    booster.load_model(bytearray(raw))  # SageMaker XGBoost >= 1.3 artifacts load this way
    return booster


def booster_from_tar(tar_bytes: bytes) -> tuple[xgb.Booster, bytes]:
    """Open a SageMaker model.tar.gz and return (booster, raw model bytes)."""
    with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:gz") as tar:
        for member in tar.getmembers():
            if member.isfile() and member.name.split("/")[-1] == MODEL_FILE:
                raw = tar.extractfile(member).read()
                return booster_from_bytes(raw), raw
    raise ValueError(f"{MODEL_FILE} not found in model archive")


def tar_from_booster(booster: xgb.Booster) -> bytes:
    """Build a SageMaker-style model.tar.gz (used by local training and tests)."""
    raw = bytes(booster.save_raw(raw_format="ubj"))
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        info = tarfile.TarInfo(MODEL_FILE)
        info.size = len(raw)
        tar.addfile(info, io.BytesIO(raw))
    return buf.getvalue()


def load_bundle(storage: Storage) -> ModelBundle | None:
    try:
        pointer = storage.get_json("models/current.json")
    except NotFound:
        return None
    version = pointer["version"]
    if version not in _CACHE:  # warm Lambda containers reuse the loaded model
        booster = booster_from_bytes(storage.get_bytes(pointer["model_key"]))
        manifest = storage.get_json(pointer["manifest_key"])
        _CACHE.clear()
        _CACHE[version] = ModelBundle(version, booster, manifest)
    return _CACHE[version]


def predict_pm25(booster: xgb.Booster, manifest: dict, x: pd.DataFrame) -> np.ndarray:
    """Predictions in ug/m3 (undoes the log1p target transform)."""
    raw = booster.predict(xgb.DMatrix(x.to_numpy(dtype="float64")))
    transform = manifest.get("target_transform")
    if transform == "log1p_residual":  # model output = log1p(future) - log1p(current)
        raw = np.expm1(raw + np.log1p(x["pm25_lag_0"].to_numpy(dtype="float64")))
    elif transform == "log1p":
        raw = np.expm1(raw)
    return np.clip(raw, 0, None)
