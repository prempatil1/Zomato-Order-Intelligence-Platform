"""Validate the offline ETA coverage artifact once, before accepting requests."""
import hashlib
import json
import math
from pathlib import Path


ETA_SHA = "82b5427f29130cbc1fc97915feee12521205b31d370a6bf84e8a6f9b01f91189"
TRAIN_SHA = "00e17bb4d25310fac693d2bebc54a64cba72cacb88742595b17b18d3ea43919d"
RESTAURANTS_SHA = "f72e23b27c5521a982e62f865a46e6a28c41c2af04d6e39a4904aa2c5b8c2631"
TRAIN_ROWS = 9568
METHOD = "eta_oof_within_10min_by_missingness"
CV = {"n_splits": 5, "shuffle": True, "random_state": 42}
TOLERANCE = 10
# Fixed before measuring coverage. At 100 observations one hit changes the rate by 1 point.
MIN_GROUP = 100


def csv_sha256(path: Path) -> str:
    """Normalize CRLF and lone CR to LF, preserving every other byte, including final LF."""
    data = path.read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    return hashlib.sha256(data).hexdigest()


def contract(model_version: str, params: dict) -> dict:
    """Use the authenticated production estimator's full shallow parameters."""
    if model_version != "sha256:" + ETA_SHA:
        raise ValueError("Unexpected production ETA fingerprint")
    return {
        "schema_version": 1, "method": METHOD, "model_sha256": ETA_SHA,
        "train_sha256_lf": TRAIN_SHA, "restaurants_sha256_lf": RESTAURANTS_SHA,
        "estimator": {"name": "Lasso", "params": params}, "cv": CV.copy(),
        "tolerance_minutes": TOLERANCE, "minimum_group_size": MIN_GROUP,
        "fallback": "overall_below_minimum",
    }


def select_confidence(groups: dict, distance_km: float | None, rider_load: float | None) -> float:
    """Use original nullable checkout fields, before any pipeline imputation."""
    key = "missing" if distance_km is None or rider_load is None else "complete"
    group = groups[key]
    return (group if group["count"] >= MIN_GROUP else groups["overall"])["coverage"]


def _unique_object(pairs: list) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate ETA confidence key: {key}")
        result[key] = value
    return result


def _validate_group(group: dict) -> None:
    if not isinstance(group, dict) or set(group) != {"count", "covered", "coverage", "rmse_minutes"}:
        raise ValueError("Invalid ETA group fields")
    n, hits = group["count"], group["covered"]
    if type(n) is not int or type(hits) is not int or not 0 <= hits <= n <= TRAIN_ROWS:
        raise ValueError("Invalid ETA group counts")
    rate, rmse = group["coverage"], group["rmse_minutes"]
    if n == 0:
        if rate is not None or rmse is not None:
            raise ValueError("Empty groups have no measured coverage or RMSE")
        return
    if type(rate) is not float or not 0 <= rate <= 1 or rate != hits / n:
        raise ValueError("ETA coverage differs from the recorded counts")
    if type(rmse) is not float or not math.isfinite(rmse) or rmse < 0:
        raise ValueError("Invalid ETA RMSE")
    if (hits == n and rmse > TOLERANCE) or rmse < TOLERANCE * math.sqrt((n - hits) / n):
        raise ValueError("ETA RMSE conflicts with the coverage counts")


def load_config(path: Path, model_version: str, params: dict) -> dict:
    """Fail closed on absent, stale or malformed evidence. No training data is needed."""
    data = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_object)
    if not isinstance(data, dict) or set(data) != {"contract", "excluded_missing_weather", "groups"}:
        raise ValueError("Invalid ETA confidence schema")
    # Canonical JSON distinguishes true from 1 and rejects NaN and infinity.
    expected = json.dumps(contract(model_version, params), sort_keys=True, allow_nan=False)
    if json.dumps(data["contract"], sort_keys=True, allow_nan=False) != expected:
        raise ValueError("ETA confidence contract differs from the deployed configuration")
    excluded, groups = data["excluded_missing_weather"], data["groups"]
    if type(excluded) is not int or not 0 <= excluded < TRAIN_ROWS:
        raise ValueError("Invalid weather exclusion count")
    if not isinstance(groups, dict) or set(groups) != {"overall", "complete", "missing"}:
        raise ValueError("Invalid ETA confidence groups")
    for group in groups.values():
        _validate_group(group)
    overall = groups["overall"]
    if overall["count"] + excluded != TRAIN_ROWS or overall["count"] < MIN_GROUP:
        raise ValueError("Insufficient or inconsistent eligible ETA population")
    parts = [groups["complete"], groups["missing"]]
    for key in ("count", "covered"):
        if sum(group[key] for group in parts) != overall[key]:
            raise ValueError(f"Inconsistent ETA group {key}")
    pooled = math.hypot(*(g["rmse_minutes"] * math.sqrt(g["count"] / overall["count"])
                          for g in parts if g["count"]))
    if not math.isclose(pooled, overall["rmse_minutes"], rel_tol=1e-12):
        raise ValueError("Inconsistent pooled ETA RMSE")
    return data
