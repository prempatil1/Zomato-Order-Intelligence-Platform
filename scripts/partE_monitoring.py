"""Offline fixture checks or an isolated, sequential TestClient benchmark."""
import argparse
from datetime import datetime, timedelta
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from mlops.monitoring import CANCEL, DEFAULT_LOG, ETA, Monitor


def validate(line: str) -> dict:
    event = json.loads(line)
    # Keep the test allow-list independent of the implementation.
    assert set(event) == {"timestamp", "model_version", "endpoint", "prediction",
                          "confidence", "confidence_kind", "latency_ms", "error"}
    assert datetime.fromisoformat(event["timestamp"]).utcoffset() == timedelta(0)
    assert event["endpoint"] in (ETA, CANCEL)
    assert math.isfinite(event["latency_ms"]) and event["latency_ms"] >= 0
    if event["error"] is not None:
        assert event["error"] in ("validation", "prediction")
        assert event["prediction"] is None and event["confidence"] is None
        assert event["confidence_kind"] == "unavailable_error"
    elif event["endpoint"] == ETA:
        assert math.isfinite(event["prediction"]) and event["prediction"] > 0
        assert event["confidence"] is None and event["confidence_kind"] == "unavailable_regression"
    else:
        assert type(event["prediction"]) is int and event["prediction"] in (0, 1)
        assert event["confidence_kind"] == "positive_class_probability"
        assert 0 <= event["confidence"] <= 1
        assert event["prediction"] == int(event["confidence"] >= 0.13)
    return event


def fixture_checks(path: Path) -> None:
    monitor = Monitor(path)
    assert monitor.snapshot()["flag_share"] is None
    for i in range(101):
        flag = int(i == 0)
        monitor.record(CANCEL, "fixture", 1.0, 200, (flag, float(flag)))
        if i == 1:
            assert monitor.snapshot()["flag_share"] == 0.5
    monitor.record(ETA, "fixture", 1.0, 200, (15.0, None))
    monitor.record(CANCEL, "fixture", 1.0, 422, None)
    monitor.record(CANCEL, "fixture", 1.0, 500, None)
    stats = monitor.snapshot()
    assert stats["predictions"] == 102 and stats["errors"] == 2
    assert stats["window_size"] == 100 and stats["flag_share"] == 0
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == len(stats["latency_ms"]) == 104
    for line in lines:
        validate(line)
    try:
        validate(json.dumps({**json.loads(lines[0]), "order_id": 123}))
    except AssertionError:
        pass
    else:
        raise AssertionError("Unexpected field accepted")
    print("Model-free monitoring fixtures passed.")


def check_errors(client, state, payload: dict, path: Path) -> None:
    """Supplemental HTTP traffic uses a separate file and counters."""
    state.monitor = Monitor(path)
    marker = "private-fixture"
    assert client.get("/health").status_code == 200
    assert client.post("/support/ask", json={}).status_code == 422
    assert client.post(CANCEL, json={"items": 0, "extra": marker},
                       headers={"Authorization": marker}).status_code == 422
    with patch.object(state.eta.pipeline, "predict", side_effect=RuntimeError(marker)):
        assert client.post(ETA, json=payload).status_code == 500
    lines = path.read_text(encoding="utf-8").splitlines()
    assert all(marker not in line for line in lines)
    assert [validate(line)["error"] for line in lines] == ["validation", "prediction"]
    stats = state.monitor.snapshot()
    assert stats["errors"] == 2 and stats["predictions"] == 0
    assert stats["flag_share"] is None and len(stats["latency_ms"]) == 2
    print("Separate HTTP validation, exception, exclusion and privacy checks passed.")


def benchmark(directory: Path) -> None:
    from app import main

    orders = pd.read_csv(main.ROOT / "data/test.csv", usecols=main.INPUTS)[main.INPUTS]
    payloads = orders.dropna().head(100).to_dict("records")
    assert len(payloads) == 100
    state = main.app.state
    original = state.monitor
    assert original.path == DEFAULT_LOG == main.ROOT / "logs/predictions.jsonl"
    monitor = Monitor(directory / "batch.jsonl")
    versions = {ETA: "sha256:" + main.ETA_SHA, CANCEL: "sha256:" + main.CANCEL_SHA}
    expected, flags = [], []
    try:
        with TestClient(main.app, raise_server_exceptions=False) as client:
            check_errors(client, state, payloads[0], directory / "errors.jsonl")
            state.monitor = monitor
            for payload in payloads:
                for endpoint in (ETA, CANCEL):
                    response = client.post(endpoint, json=payload)
                    assert response.status_code == 200, (endpoint, response.status_code)
                    body = response.json()
                    assert body["model_version"] == versions[endpoint]
                    if endpoint == ETA:
                        expected.append((endpoint, body["eta_minutes"], None))
                    else:
                        assert body["threshold"] == state.threshold == 0.13
                        flags.append(body["flag"])
                        expected.append((endpoint, body["flag"], body["cancel_probability"]))
    finally:
        state.monitor = original

    lines = monitor.path.read_text(encoding="utf-8").splitlines()
    stats = monitor.snapshot()
    timings = stats["latency_ms"]
    assert stats["predictions"] == len(expected) == len(lines) == len(timings) == 200
    assert stats["errors"] == 0 and stats["window_size"] == len(flags) == 100
    assert stats["flag_share"] == sum(flags) / 100
    for line, (endpoint, prediction, score), elapsed in zip(lines, expected, timings, strict=True):
        entry = validate(line)
        assert entry["endpoint"] == endpoint and entry["model_version"] == versions[endpoint]
        assert entry["error"] is None and entry["latency_ms"] == elapsed
        assert entry["prediction"] == prediction and entry["confidence"] == score
    p50, p95, p99 = np.percentile(timings, [50, 95, 99])
    assert 0 <= p50 <= p95 <= p99
    print("Production default: logs/predictions.jsonl. Benchmark used separate temporary storage.")
    print("100 ETA + 100 cancellation requests, 200 successes, 0 errors, 200 records")
    print(f"Flagged {sum(flags)}/100, gauge={stats['flag_share']:.2%}")
    print(f"Latency (ms) P50={p50:.6f} P95={p95:.6f} P99={p99:.6f}")
    print("First 20 measured records:")
    print("\n".join(lines[:20]))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run verification with assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    with TemporaryDirectory() as temp:
        if args.check_only:
            fixture_checks(Path(temp) / "fixtures.jsonl")
        else:
            benchmark(Path(temp))
