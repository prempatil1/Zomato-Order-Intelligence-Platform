"""Offline fixture checks or an isolated, sequential TestClient benchmark."""
import argparse
from copy import deepcopy
from datetime import datetime, timedelta
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from app.eta_confidence import ETA_SHA, TRAIN_ROWS, contract, load_config, select_confidence
from mlops.monitoring import CANCEL, DEFAULT_LOG, ETA, Monitor
from scripts.partE_eta_confidence import publish, summarize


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
        assert event["confidence_kind"] == "eta_oof_within_10min_by_missingness"
        assert type(event["confidence"]) is float and 0 <= event["confidence"] <= 1
    else:
        assert type(event["prediction"]) is int and event["prediction"] in (0, 1)
        assert event["confidence_kind"] == "positive_class_probability"
        assert 0 <= event["confidence"] <= 1
        assert event["prediction"] == int(event["confidence"] >= 0.13)
    return event


def confidence_checks(path: Path) -> None:
    """Synthetic residuals only. Exercise the real parser without opening a model."""
    version = "sha256:" + ETA_SHA
    params = {"alpha": 0.5}  # Stand-in for parameters supplied by the authenticated loader.
    assert summarize(np.array([-10.0, 10.0, 10.00001, -10.00001]))["covered"] == 2
    for size in (0, 99, 100):
        complete = np.zeros(TRAIN_ROWS - 1 - size)
        missing = np.full(size, 12.0)
        groups = {"overall": summarize(np.concatenate([complete, missing])),
                  "complete": summarize(complete), "missing": summarize(missing)}
        data = {"contract": contract(version, params), "excluded_missing_weather": 1,
                "groups": groups}
        path.write_text(json.dumps(data), encoding="utf-8")
        loaded = load_config(path, version, params)["groups"]
        assert select_confidence(loaded, 2.5, 0.0) == 1.0
        expected = loaded["overall"]["coverage"] if size < 100 else 0.0
        for distance, load in ((None, 1.0), (2.5, None), (None, None)):
            assert select_confidence(loaded, distance, load) == expected

    def reject(text: str) -> None:
        path.write_text(text, encoding="utf-8")
        try:
            load_config(path, version, params)
        except ValueError:
            return
        raise AssertionError("Malformed ETA confidence accepted")

    raw = json.dumps(data)
    # A semantically identical artifact must retain its original formatting.
    publish(path, data, version, params)
    assert path.read_text(encoding="utf-8") == raw
    changed = deepcopy(data)
    changed["groups"]["missing"] = summarize(np.full(100, 14.0))
    changed["groups"]["overall"] = summarize(np.concatenate([complete, np.full(100, 14.0)]))
    try:
        publish(path, changed, version, params)
    except ValueError as exc:
        assert "Existing ETA confidence differs" in str(exc)
    else:
        raise AssertionError("Different ETA evidence replaced a previous artifact")
    assert path.read_text(encoding="utf-8") == raw
    reject(raw.replace('"count":', '"count": 1, "count":', 1))
    reject(raw[:-1])
    for key, value in (("model_sha256", "0" * 64), ("cv", {}), ("schema_version", True),
                       ("tolerance_minutes", 11), ("estimator", {}), ("unknown", 0)):
        invalid = deepcopy(data)
        invalid["contract"][key] = value
        reject(json.dumps(invalid))
    for key, value in (("count", 101), ("count", True), ("covered", -1), ("covered", 101),
                       ("coverage", 0.5), ("coverage", 1.01), ("coverage", math.nan),
                       ("rmse_minutes", math.inf), ("rmse_minutes", 13.0), ("extra", 0)):
        invalid = deepcopy(data)
        invalid["groups"]["missing"][key] = value
        reject(json.dumps(invalid))
    reject(json.dumps({**data, "excluded_missing_weather": 0}))
    print("Model-free ETA coverage, group selection, fallback and validation checks passed.")


def fixture_checks(path: Path) -> None:
    confidence_checks(path.with_name("fixture_config.json"))
    monitor = Monitor(path)
    assert monitor.snapshot()["flag_share"] is None
    for i in range(101):
        flag = int(i == 0)
        monitor.record(CANCEL, "fixture", 1.0, 200, (flag, float(flag)))
        if i == 1:
            assert monitor.snapshot()["flag_share"] == 0.5
    monitor.record(ETA, "fixture", 1.0, 200, (15.0, 0.75))
    monitor.record(CANCEL, "fixture", 1.0, 422, None)
    monitor.record(ETA, "fixture", 1.0, 500, None)
    stats = monitor.snapshot()
    assert stats["predictions"] == 102 and stats["errors"] == 2
    assert stats["window_size"] == 100 and stats["flag_share"] == 0
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == len(stats["latency_ms"]) == 104
    for line in lines:
        validate(line)
    assert validate(lines[101])["confidence"] == 0.75
    assert [validate(line)["error"] for line in lines[-2:]] == ["validation", "prediction"]
    monitor.record(CANCEL, "fixture", 1.0, 200, (1, 0.13))
    assert validate(path.read_text(encoding="utf-8").splitlines()[-1])["confidence"] == 0.13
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


def check_missing_inputs(client, state, payload: dict, path: Path) -> None:
    """Keep all supplemental ETA successes outside the timed batch."""
    from app.main import Checkout

    state.monitor = Monitor(path)
    group = state.eta_groups["missing"]
    expected = group if group["count"] >= 100 else state.eta_groups["overall"]
    for updates in ({"distance_km": None}, {"rider_load": None},
                    {"distance_km": None, "rider_load": None}):
        body = {**payload, **updates}
        direct = float(state.eta.pipeline.predict(Checkout.model_validate(body).frame())[0])
        response = client.post(ETA, json=body)
        assert response.status_code == 200
        assert response.json() == {"eta_minutes": direct, "model_version": state.eta.version}
        entry = validate(path.read_text(encoding="utf-8").splitlines()[-1])
        assert entry["endpoint"] == ETA and entry["model_version"] == state.eta.version
        assert entry["prediction"] == direct and entry["confidence"] == expected["coverage"]
    assert len(path.read_text(encoding="utf-8").splitlines()) == 3
    assert state.monitor.snapshot()["predictions"] == 3
    print("Separate missing-distance, missing-load and both-missing ETA checks passed.")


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
            check_missing_inputs(client, state, payloads[0], directory / "missing.jsonl")
            group = state.eta_groups["complete"]
            complete = group if group["count"] >= 100 else state.eta_groups["overall"]
            # One-row calls mirror serving exactly, outside the HTTP latency measurements.
            direct = [float(state.eta.pipeline.predict(main.Checkout.model_validate(p).frame())[0])
                      for p in payloads]
            state.monitor = monitor
            for payload, offline_eta in zip(payloads, direct, strict=True):
                for endpoint in (ETA, CANCEL):
                    response = client.post(endpoint, json=payload)
                    assert response.status_code == 200, (endpoint, response.status_code)
                    body = response.json()
                    assert body["model_version"] == versions[endpoint]
                    if endpoint == ETA:
                        assert set(body) == {"eta_minutes", "model_version"}
                        assert body["eta_minutes"] == offline_eta
                        expected.append((endpoint, offline_eta, complete["coverage"]))
                    else:
                        assert set(body) == {"cancel_probability", "flag", "threshold", "model_version"}
                        assert body["threshold"] == state.threshold == 0.13
                        assert body["flag"] == int(body["cancel_probability"] >= 0.13)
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
    print("All 100 ETA responses equal direct predictions and logs match the confidence config.")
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
