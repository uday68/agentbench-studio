"""AWS Lambda trace ingestion handler archiving agent telemetry events to Amazon S3."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from typing import Any


def lambda_handler(event: dict[str, Any], context: Any) -> dict[str, Any]:
    """Persists an incoming AgentBench RunResult payload into S3 partitioned by date/framework."""
    import boto3  # type: ignore

    bucket = os.environ["AWS_S3_BUCKET"]
    framework = event.get("framework", "unknown")
    task_id = event.get("task_id", "unknown")
    day = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    key = f"lambda-traces/{day}/{framework}/{task_id}.json"

    s3 = boto3.client("s3")
    s3.put_object(
        Bucket=bucket,
        Key=key,
        Body=json.dumps(event).encode("utf-8"),
        ContentType="application/json",
    )
    return {"statusCode": 200, "bucket": bucket, "key": key}
