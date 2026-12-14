"""Single-worker prediction telemetry. No request or response bodies are inspected."""
from collections import deque
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from threading import Lock
from time import perf_counter

from fastapi import FastAPI, Request
from starlette.concurrency import run_in_threadpool

from app.eta_confidence import METHOD as ETA_CONFIDENCE_KIND


DEFAULT_LOG = Path(__file__).resolve().parents[1] / "logs" / "predictions.jsonl"
ETA = "/predict/eta"
CANCEL = "/predict/cancel-risk"
FIELDS = frozenset({
    "timestamp", "model_version", "endpoint", "prediction", "confidence",
    "confidence_kind", "latency_ms", "error",
})


class Monitor:
    """Serialize appends and metric updates in one process, in completion order."""

    def __init__(self, path: Path = DEFAULT_LOG):
        self.path = path
        self._lock = Lock()
        self._success = self._errors = 0
        self._flags = deque(maxlen=100)
        self._latencies = []

    def record(self, endpoint: str, version: str, elapsed: float, status: int,
               result: tuple[float | int, float] | None) -> None:
        # Only endpoint code supplies result. Validation errors never reach it.
        success = status == 200 and result is not None
        error = None if success else ("validation" if status == 422 else "prediction")
        prediction, confidence = result if success else (None, None)
        if success and (type(confidence) is not float or not math.isfinite(confidence)
                        or not 0 <= confidence <= 1):
            raise ValueError("Invalid prediction confidence")
        kind = "positive_class_probability" if endpoint == CANCEL else ETA_CONFIDENCE_KIND
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "model_version": version, "endpoint": endpoint, "prediction": prediction,
            "confidence": confidence, "confidence_kind": kind if success else "unavailable_error",
            "latency_ms": elapsed, "error": error,
        }
        if endpoint not in (ETA, CANCEL) or entry.keys() != FIELDS:
            raise ValueError("Unexpected monitoring schema")
        line = json.dumps(entry, allow_nan=False, separators=(",", ":"))
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as stream:
                stream.write(line + "\n")
            self._latencies.append(elapsed)
            if success:
                self._success += 1
                if endpoint == CANCEL:
                    self._flags.append(prediction)
            else:
                self._errors += 1

    def snapshot(self) -> dict:
        with self._lock:
            n = len(self._flags)
            return {
                "predictions": self._success, "errors": self._errors,
                "window_size": n, "flag_share": sum(self._flags) / n if n else None,
                "latency_ms": tuple(self._latencies),
            }


def install_monitoring(app: FastAPI) -> None:
    app.state.monitor = Monitor()

    @app.middleware("http")
    async def observe(request: Request, call_next):
        path = request.scope["path"]
        if request.method != "POST" or path not in (ETA, CANCEL):
            return await call_next(request)
        state = request.app.state
        model = state.eta if path == ETA else state.cancel
        monitor = state.monitor
        started = perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            return response
        finally:
            # One terminal event even if validation or the predictor raises.
            elapsed = (perf_counter() - started) * 1000
            await run_in_threadpool(monitor.record, path, model.version, elapsed, status,
                                    getattr(request.state, "prediction_result", None))
