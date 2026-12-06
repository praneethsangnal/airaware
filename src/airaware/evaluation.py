"""Champion/challenger gate. A freshly trained model only goes live if it beats BOTH the
"nothing changes" baseline and the model currently serving, on a week it never saw."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import MIN_IMPROVEMENT
from .features import to_matrix
from .model_io import (MODEL_FILE, booster_from_tar, load_bundle, predict_pm25)
from .storage import NotFound, Storage
from .timeutil import utc_now


def _scores(y_true: np.ndarray, y_pred: np.ndarray, horizon: np.ndarray) -> dict:
    err = y_pred - y_true
    per_h = {int(h): float(np.abs(err[horizon == h]).mean()) for h in np.unique(horizon)}
    return {
        "mae": float(np.abs(err).mean()),
        "rmse": float(np.sqrt((err ** 2).mean())),
        "mae_by_horizon": per_h,
    }


def score_booster(booster, manifest: dict, holdout: pd.DataFrame) -> dict | None:
    cols = manifest["feature_columns"]
    if any(c not in holdout.columns for c in cols):
        return None  # live model uses features this holdout lacks -> can't compare
    pred = predict_pm25(booster, manifest, to_matrix(holdout, cols))
    return _scores(holdout["y_raw"].to_numpy(), pred, holdout["horizon"].to_numpy())


def decide(candidate: dict, current: dict | None, baseline: dict,
           min_improvement: float = MIN_IMPROVEMENT) -> tuple[bool, list[str]]:
    reasons = []
    if candidate["mae"] >= baseline["mae"]:
        reasons.append(f"does not beat persistence baseline (MAE {candidate['mae']:.2f} "
                       f">= {baseline['mae']:.2f})")
    if current is not None and candidate["mae"] > current["mae"] * (1 - min_improvement):
        reasons.append(f"not at least {min_improvement:.0%} better than the live model "
                       f"(MAE {candidate['mae']:.2f} vs {current['mae']:.2f})")
    return (not reasons), reasons


def evaluate_and_promote(storage: Storage, run_id: str, model_tar: bytes,
                         min_improvement: float = MIN_IMPROVEMENT) -> dict:
    manifest = storage.get_json(f"training/{run_id}/manifest.json")
    holdout = storage.get_parquet(f"training/{run_id}/holdout.parquet")
    holdout["ts"] = holdout["ts"].astype("datetime64[ns]")

    booster, raw = booster_from_tar(model_tar)
    cand = score_booster(booster, manifest, holdout)
    base = _scores(holdout["y_raw"].to_numpy(), holdout["persistence"].to_numpy(),
                   holdout["horizon"].to_numpy())

    live = load_bundle(storage)
    cur = score_booster(live.booster, live.manifest, holdout) if live else None

    promote, reasons = decide(cand, cur, base, min_improvement)
    result = {
        "run_id": run_id,
        "evaluated_at": utc_now().isoformat(),
        "promoted": promote,
        "reasons_not_promoted": reasons,
        "candidate": cand,
        "current": cur,
        "current_version": live.version if live else None,
        "persistence_baseline": base,
        "holdout_rows": len(holdout),
    }
    storage.put_json(f"evaluations/{run_id}.json", result)
    if promote:
        storage.put_bytes(f"models/{run_id}/{MODEL_FILE}", raw)
        storage.put_json(f"models/{run_id}/manifest.json", manifest)
        storage.put_json(f"models/{run_id}/metrics.json", result)
        storage.put_json("models/current.json", {
            "version": run_id,
            "model_key": f"models/{run_id}/{MODEL_FILE}",
            "manifest_key": f"models/{run_id}/manifest.json",
            "promoted_at": utc_now().isoformat(),
            "holdout_mae": cand["mae"],
        })
    return result


def summarize(result: dict) -> str:
    c, b = result["candidate"], result["persistence_baseline"]
    head = "PROMOTED" if result["promoted"] else "NOT promoted"
    lines = [f"AirAware retrain {result['run_id']}: {head}",
             f"candidate MAE {c['mae']:.2f} ug/m3 | persistence {b['mae']:.2f}"
             + (f" | live model {result['current']['mae']:.2f}" if result["current"] else "")]
    lines += [f"- {r}" for r in result["reasons_not_promoted"]]
    return "\n".join(lines)
