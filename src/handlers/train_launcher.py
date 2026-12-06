"""Every 14 days: build the training set from S3, then start a SageMaker training job with
the BUILT-IN XGBoost algorithm. (Also run it once by hand to create the first model.)"""
from __future__ import annotations

import os

import boto3

from airaware.common import get_storage, log, notify
from airaware.config import MIN_TRAIN_ROWS
from airaware.timeutil import utc_now
from airaware.training import build_dataset, get_hyperparams, write_training_artifacts


def _channel(storage, name: str, run_id: str) -> dict:
    return {
        "ChannelName": name,
        "ContentType": "text/csv",  # label in first column, no header (SageMaker docs)
        "DataSource": {"S3DataSource": {
            "S3DataType": "S3Prefix",
            "S3Uri": storage.s3_uri(f"training/{run_id}/{name}/"),
            "S3DataDistributionType": "FullyReplicated",
        }},
    }


def handler(event, context):
    storage = get_storage()
    run_id = utc_now().strftime("%Y%m%dT%H%M%S")
    ds = build_dataset(storage)
    if len(ds.train) < MIN_TRAIN_ROWS or ds.val.empty or ds.holdout.empty:
        msg = (f"Not enough data to train yet: train={len(ds.train)} (need {MIN_TRAIN_ROWS}), "
               f"validation={len(ds.val)}, holdout={len(ds.holdout)}")
        notify("AirAware retrain skipped", msg)
        log("train_skipped", reason=msg)
        return {"status": "skipped", "reason": msg}

    hyperparams = get_hyperparams(storage)
    write_training_artifacts(storage, run_id, ds, hyperparams)

    job_name = f"airaware-{run_id}"
    boto3.client("sagemaker").create_training_job(
        TrainingJobName=job_name,
        RoleArn=os.environ["SAGEMAKER_ROLE_ARN"],
        AlgorithmSpecification={"TrainingImage": os.environ["XGBOOST_IMAGE_URI"],
                                "TrainingInputMode": "File"},
        HyperParameters={k: str(v) for k, v in hyperparams.items()},
        InputDataConfig=[_channel(storage, "train", run_id), _channel(storage, "validation", run_id)],
        OutputDataConfig={"S3OutputPath": storage.s3_uri("sagemaker-output")},
        ResourceConfig={"InstanceType": os.environ.get("TRAINING_INSTANCE_TYPE", "ml.m5.large"),
                        "InstanceCount": 1, "VolumeSizeInGB": 10},
        StoppingCondition={"MaxRuntimeInSeconds": 3600},
        Tags=[{"Key": "project", "Value": "airaware"}],
    )
    log("training_started", job=job_name, rows=len(ds.train))
    return {"status": "started", "job": job_name, "train_rows": len(ds.train)}
