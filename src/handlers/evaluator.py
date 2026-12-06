"""Fires when a SageMaker training job finishes. Scores the new model on the untouched
holdout week and promotes it ONLY if it beats the baseline and the live model."""
from __future__ import annotations

import os

from airaware.common import get_storage, log, notify
from airaware.config import MIN_IMPROVEMENT
from airaware.evaluation import evaluate_and_promote, summarize

PREFIX = "airaware-"


def handler(event, context):
    detail = event["detail"]
    job, status = detail["TrainingJobName"], detail["TrainingJobStatus"]
    run_id = job.removeprefix(PREFIX)
    if status != "Completed":
        notify(f"AirAware training {status}", f"{job} ended with status {status}. Live model unchanged.")
        return {"status": status}

    storage = get_storage()
    uri = detail["ModelArtifacts"]["S3ModelArtifacts"]
    tar = storage.get_bytes(storage.key_from_uri(uri))
    min_improvement = float(os.environ.get("MIN_IMPROVEMENT", MIN_IMPROVEMENT))
    result = evaluate_and_promote(storage, run_id, tar, min_improvement)
    log("evaluation_done", run_id=run_id, promoted=result["promoted"], mae=result["candidate"]["mae"])
    notify("AirAware retrain result", summarize(result))
    return {"status": "evaluated", "promoted": result["promoted"]}
