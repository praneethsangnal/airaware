"""Daily: wake the database. When RDS reports 'started' (EventBridge), the loader runs.
If the instance is already up (no event will fire), call the loader directly."""
from __future__ import annotations

import os

import boto3

from airaware.common import invoke_async, log


def handler(event, context):
    rds = boto3.client("rds")
    ident = os.environ["DB_INSTANCE_ID"]
    status = rds.describe_db_instances(DBInstanceIdentifier=ident)["DBInstances"][0]["DBInstanceStatus"]
    log("db_status", status=status)
    if status == "stopped":
        rds.start_db_instance(DBInstanceIdentifier=ident)
        return {"action": "started"}
    if status == "available":
        invoke_async("LOADER_FUNCTION", {"source": "db_start_already_available"})
        return {"action": "already_available"}
    return {"action": "none", "status": status}  # starting/stopping/etc: try again tomorrow
