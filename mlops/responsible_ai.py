"""Audit the frozen cancellation decision and proposed contact policy."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from mlops.pipeline_gates import load_candidate
from src.features import INPUTS


CITIES = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai", "Pune"]
FILES = ["restaurants.csv", "customers.csv", "orders.csv", "anomaly_truth.csv",
         "interactions.csv", "tickets.csv", "help_center.json", "golden_set.json"]
REPORT = Path("reports/partE_serving_and_responsible_ai.md")
FLAG = 0.13
CALL = 0.20  # First Part B OOF sweep point with at most half the 0.13 workload.


def json_keys(value, prefix=""):
    """Collect keys across all records, including any nested objects."""
    if isinstance(value, list):
        for item in value:
            yield from json_keys(item, prefix)
    elif isinstance(value, dict):
        for key, child in value.items():
            yield prefix + key
            yield from json_keys(child, prefix + key + ".")


def verify_inventory() -> None:
    expected = set()
    for name in FILES:
        path = Path("data") / name
        if name.endswith(".csv"):
            with path.open(encoding="utf-8-sig", newline="") as stream:
                fields = next(csv.reader(stream))
            assert len(fields) == len(set(fields))
        else:
            fields = set(json_keys(json.loads(path.read_bytes())))
        assert fields
        expected.update((name, field) for field in fields)

    documented = set()
    content = REPORT.read_text(encoding="utf-8").split("<!-- privacy-start -->")[1]
    for line in content.split("<!-- privacy-end -->")[0].splitlines():
        if not line.startswith("| ") or line.startswith("| File |"):
            continue
        name, field, category, reason = [v.strip() for v in line.strip("|").split("|")]
        assert category in {"Direct identifier", "Quasi-identifier", "Non-identifying"}
        assert reason and (name, field) not in documented
        documented.add((name, field))
    assert documented == expected, f"Inventory mismatch: {documented ^ expected}"
    print(f"Privacy inventory matched {len(expected)} fields across {len(FILES)} generated files.")


def ratio(numerator, denominator):
    return numerator / denominator if denominator else np.nan


def city_metrics(actual, flags) -> dict:
    tn, fp, fn, tp = confusion_matrix(actual, flags, labels=[0, 1]).ravel()
    n = len(actual)
    assert tn + fp + fn + tp == n and tp + fn == sum(actual)
    return {"Orders": n, "Positives": tp + fn, "TP": tp, "FP": fp, "TN": tn, "FN": fn,
            "Selection": ratio(tp + fp, n), "TPR": ratio(tp, tp + fn),
            "FPR": ratio(fp, fp + tn), "Precision": ratio(tp, tp + fp)}


def disparities(table: pd.DataFrame) -> dict:
    # Propagate undefined city metrics instead of silently dropping a city.
    selection = table["Selection"].to_numpy()
    recall = table["TPR"].to_numpy()
    relative = ratio(selection.min(), selection.max())
    return {"Demographic parity difference": np.ptp(selection),
            "Equal opportunity difference": np.ptp(recall),
            "Selection ratio": relative,
            "Ratio below 0.80": bool(relative < 0.80) if np.isfinite(relative) else "Undefined"}


def bands(scores: np.ndarray) -> np.ndarray:
    return np.searchsorted([FLAG, CALL], scores, side="right")


def oversight(actual: np.ndarray, scores: np.ndarray) -> pd.DataFrame:
    assignment = bands(scores)
    rows = []
    for index, (interval, action) in enumerate([
        ("[0, 0.13)", "No action"), ("[0.13, 0.20)", "Confirmation"), ("[0.20, 1]", "Human call")
    ]):
        subset = actual[assignment == index]
        n, positives = len(subset), int(subset.sum())
        # Costs apply to the existing binary decision, before any intervention.
        cost = 120 * positives if index == 0 else 15 * (n - positives)
        rows.append([interval, action, n, n * 1000 / len(actual), positives,
                     ratio(positives, n), cost, cost * 1000 / len(actual)])
    table = pd.DataFrame(rows, columns=["Interval", "Action", "Orders", "Per 1000",
                                        "Positives", "Rate", "Error INR", "Error INR/1000"])
    assert table.Orders.sum() == len(actual) and table.Positives.sum() == actual.sum()
    assert np.isclose(table["Per 1000"].sum(), 1000, rtol=0, atol=1e-9)
    assert table.Orders.iloc[1:].sum() == (scores >= FLAG).sum()
    return table


def fixtures() -> None:
    m = city_metrics([1, 1, 0, 0, 0], [1, 0, 1, 1, 0])
    assert (m["TP"], m["FP"], m["TN"], m["FN"]) == (1, 2, 1, 1)
    assert (m["Selection"], m["TPR"], m["FPR"], m["Precision"]) == (3/5, 1/2, 2/3, 1/3)
    empty = city_metrics([0, 0], [0, 0])
    assert np.isnan(empty["TPR"]) and np.isnan(empty["Precision"])
    assert np.isnan(city_metrics([1, 1], [1, 0])["FPR"])
    assert disparities(pd.DataFrame([empty]))["Ratio below 0.80"] == "Undefined"
    sample = pd.DataFrame({"Selection": [0.2, 0.5], "TPR": [0.25, 0.75]})
    gaps = disparities(sample)
    assert np.isclose(gaps["Demographic parity difference"], 0.3)
    assert gaps["Equal opportunity difference"] == 0.5
    assert gaps["Selection ratio"] == 0.4 and gaps["Ratio below 0.80"]
    sample["Selection"] = [0.4, 0.5]
    assert not disparities(sample)["Ratio below 0.80"]
    scores = np.array([0, 0.129, FLAG, 0.199, CALL, 1])
    assert bands(scores).tolist() == [0, 0, 1, 1, 2, 2]
    table = oversight(np.array([0, 1, 0, 1, 0, 1]), scores)
    assert table.Orders.tolist() == [2, 2, 2] and table["Error INR"].tolist() == [120, 15, 15]
    verify_inventory()
    print("Fairness and oversight fixtures passed.")


def evaluate() -> None:
    test = pd.read_csv("data/test.csv", skip_blank_lines=False)
    assert len(test) == 2392 and set(test.city) == set(CITIES)
    assert test.cancelled.isin([0, 1]).all() and test.cancelled.sum() == 157
    actual = test.cancelled.to_numpy(dtype=int)
    _, classifier, positive, threshold = load_candidate()
    assert threshold == FLAG
    scores = classifier.predict_proba(test[INPUTS])[:, positive]
    assert scores.shape == (2392,) and np.isfinite(scores).all()
    assert ((scores >= 0) & (scores <= 1)).all()
    flags = (scores >= threshold).astype(int)
    assert flags.sum() == 313
    rows = []
    for city in CITIES:
        mask = test.city.eq(city).to_numpy(dtype=bool)
        rows.append({"City": city, **city_metrics(actual[mask], flags[mask])})
    table = pd.DataFrame(rows)
    assert table.Orders.sum() == 2392 and table.Positives.sum() == 157
    assert table[["TN", "FP", "FN", "TP"]].sum().tolist() == [2003, 232, 76, 81]
    assert table.TP.sum() + table.FP.sum() == flags.sum()
    policy = oversight(actual, scores)
    assert policy["Error INR"].sum() == 12600
    for evidence in (table, pd.DataFrame([disparities(table)]), policy):
        print(evidence.astype(object).fillna("Undefined").to_markdown(index=False, floatfmt=".8f"))
    print("Reconciled 2392 orders, 157 positives, 313 flags and INR 12600 binary error cost.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run verification with assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true", help="Fixtures and schema audit only")
    args = parser.parse_args()
    fixtures()
    if not args.check_only:
        evaluate()
