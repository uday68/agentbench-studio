"""Tests for 150-task benchmark runner, statistical metrics, and AWS/local trace sink."""

import json
from pathlib import Path

from agentbench.aws_telemetry import TraceSink
from agentbench.benchmark import generate_task_suite, render_markdown_report, run_benchmark


def test_150_task_benchmark_produces_valid_metrics_and_spool(tmp_path: Path):
    tasks = generate_task_suite(150)
    assert len(tasks) == 150
    assert {t.category for t in tasks} == {"multi_step_tool", "extraction", "reasoning"}

    spool = tmp_path / "traces.jsonl"
    rows, results = run_benchmark(n_tasks=150, spool_path=spool)
    assert len(rows) == 8  # 4 frameworks x 2 providers
    assert len(results) == 1200

    for row in rows:
        assert row.total_tasks == 150
        assert 0.80 <= row.accuracy <= 1.0
        assert row.p50_latency_ms > 0
        assert row.p95_latency_ms >= row.p50_latency_ms
        assert row.total_cost_usd > 0

    lines = spool.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1200
    first = json.loads(lines[0])
    assert "task_id" in first and "steps" in first

    report = render_markdown_report(rows, 150)
    assert "AgentBench Studio — 150-Task Benchmark Report" in report
    assert "langchain" in report and "langgraph" in report and "crewai" in report and "autogen" in report


def test_trace_sink_handles_offline_without_aws_env(tmp_path: Path):
    _, results = run_benchmark(n_tasks=3, frameworks=("langchain",), providers=("openai",))
    sink = TraceSink(local_spool_path=tmp_path / "one.jsonl", s3_bucket=None, lambda_function=None)
    status = sink.emit(results[0])
    assert status["s3_uploaded"] is False
    assert status["lambda_invoked"] is False
    assert Path(status["local_spool"]).exists()
