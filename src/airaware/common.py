"""Small helpers used by the Lambda handlers: storage, logging, metrics, alerts, secrets."""
from __future__ import annotations

import json
import os
import time

from .config import storage_uri
from .storage import Storage

_SECRET_CACHE: dict[str, str] = {}


def get_storage() -> Storage:
    return Storage(storage_uri())


def log(event: str, **fields) -> None:
    print(json.dumps({"event": event, **fields}, default=str))


def emit_metric(name: str, value: float, unit: str = "Count") -> None:
    """CloudWatch Embedded Metric Format: a plain log line becomes a metric (no API call)."""
    print(json.dumps({
        "_aws": {
            "Timestamp": int(time.time() * 1000),
            "CloudWatchMetrics": [{
                "Namespace": "AirAware",
                "Dimensions": [[]],
                "Metrics": [{"Name": name, "Unit": unit}],
            }],
        },
        name: value,
    }))


def notify(subject: str, message: str) -> None:
    topic = os.environ.get("SNS_TOPIC_ARN")
    if not topic:
        log("notify_skipped_no_topic", subject=subject, message=message)
        return
    import boto3

    boto3.client("sns").publish(TopicArn=topic, Subject=subject[:100], Message=message)


def get_openaq_key() -> str:
    if os.environ.get("OPENAQ_API_KEY"):
        return os.environ["OPENAQ_API_KEY"]
    name = os.environ["OPENAQ_API_KEY_PARAM"]
    if name not in _SECRET_CACHE:
        import boto3

        resp = boto3.client("ssm").get_parameter(Name=name, WithDecryption=True)
        _SECRET_CACHE[name] = resp["Parameter"]["Value"]
    return _SECRET_CACHE[name]


def invoke_async(function_name_env: str, payload: dict) -> None:
    """Fire-and-forget invoke of the next pipeline stage. No-op when the env var is unset
    (local runs and tests call stages explicitly)."""
    name = os.environ.get(function_name_env)
    if not name:
        log("invoke_skipped", target=function_name_env)
        return
    import boto3

    boto3.client("lambda").invoke(FunctionName=name, InvocationType="Event",
                                  Payload=json.dumps(payload).encode())
