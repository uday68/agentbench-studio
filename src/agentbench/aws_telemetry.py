"""AWS S3 and AWS Lambda trace sink with local JSONL spool fallback for offline testing."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from agentbench.models import RunResult


class TraceSink:
    """Persists structured agent execution traces to AWS S3 / Lambda or local JSONL."""

    def __init__(
        self,
        local_spool_path: str | Path = "artifacts/agent_traces.jsonl",
        s3_bucket: str | None = None,
        lambda_function: str | None = None,
    ) -> None:
        self.local_spool_path = Path(local_spool_path)
        self.s3_bucket = s3_bucket or os.getenv("AWS_S3_BUCKET")
        self.lambda_function = lambda_function or os.getenv("AWS_LAMBDA_FUNCTION")

    def emit(self, result: RunResult) -> dict[str, Any]:
        payload = result.to_dict()
        self.local_spool_path.parent.mkdir(parents=True, exist_ok=True)
        with self.local_spool_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(payload) + "\n")

        status: dict[str, Any] = {
            "local_spool": str(self.local_spool_path),
            "s3_uploaded": False,
            "lambda_invoked": False,
        }

        if self.s3_bucket or self.lambda_function:
            try:
                import boto3  # type: ignore

                if self.s3_bucket:
                    s3 = boto3.client("s3")
                    key = f"traces/{result.framework}/{result.task_id}.json"
                    s3.put_object(
                        Bucket=self.s3_bucket,
                        Key=key,
                        Body=json.dumps(payload).encode("utf-8"),
                        ContentType="application/json",
                    )
                    status["s3_uploaded"] = True
                    status["s3_key"] = key

                if self.lambda_function:
                    lam = boto3.client("lambda")
                    lam.invoke(
                        FunctionName=self.lambda_function,
                        InvocationType="Event",
                        Payload=json.dumps(payload).encode("utf-8"),
                    )
                    status["lambda_invoked"] = True
            except Exception as exc:
                status["aws_warning"] = str(exc)

        return status
