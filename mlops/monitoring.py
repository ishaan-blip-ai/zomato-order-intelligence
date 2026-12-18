"""In-memory monitoring: a counter, a gauge and a latency distribution.

Counter : total predictions and total errors.
Gauge   : share of the last 100 cancel-risk predictions that were flagged.
Latency : all observed latencies, summarised as P50/P95/P99.
"""
from __future__ import annotations

from collections import deque
import numpy as np

_state = {
    "total": 0,
    "errors": 0,
    "latencies": [],
    "cancel_flags": deque(maxlen=100),
}


def record(endpoint: str, prediction, confidence: float, latency_ms: float) -> None:
    _state["total"] += 1
    _state["latencies"].append(float(latency_ms))
    if endpoint == "/predict/cancel-risk":
        _state["cancel_flags"].append(int(prediction))


def record_error() -> None:
    _state["errors"] += 1


def counters() -> dict:
    return {"total_predictions": _state["total"], "total_errors": _state["errors"]}


def flagged_gauge() -> float:
    flags = _state["cancel_flags"]
    return float(np.mean(flags)) if flags else 0.0


def latency_percentiles() -> dict:
    lat = _state["latencies"]
    if not lat:
        return {"p50": 0.0, "p95": 0.0, "p99": 0.0, "n": 0}
    arr = np.array(lat)
    return {"p50": float(np.percentile(arr, 50)), "p95": float(np.percentile(arr, 95)),
            "p99": float(np.percentile(arr, 99)), "n": len(arr)}


def reset() -> None:
    _state["total"] = 0
    _state["errors"] = 0
    _state["latencies"] = []
    _state["cancel_flags"].clear()
