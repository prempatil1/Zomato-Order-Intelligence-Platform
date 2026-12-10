"""Descriptive abnormal-basket detection on the full Part A cleaned-order universe."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import precision_recall_fscore_support


FEATURES = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load"]


def prepare_orders(train_path: Path, test_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return an independent five-feature matrix indexed by order ID and its imputation audit."""
    partitions = []
    for path, expected in ((train_path, 9568), (test_path, 2392)):
        frame = pd.read_csv(path, usecols=["order_id", *FEATURES], dtype={"order_id": "Int64"},
                            skip_blank_lines=False).set_index("order_id")
        if len(frame) != expected or frame.index.hasnans or not frame.index.is_unique:
            raise ValueError(f"{path}: expected {expected} distinct orders with nonmissing IDs.")
        partitions.append(frame.loc[:, FEATURES])
    if not partitions[0].index.intersection(partitions[1].index).empty:
        raise ValueError("Part A train and test order IDs overlap.")
    original = pd.concat(partitions, verify_integrity=True).astype("float64")
    assert original.shape == (11960, 5)
    if np.isinf(original.to_numpy()).any():
        raise ValueError("An observed detector input is infinite.")
    extreme = original["items"].between(25, 39) & original["order_value_inr"].between(14000, 40000)
    assert extreme.any(), "Expected valid extreme baskets in the original cleaned partitions."
    medians = original.median()
    if not np.isfinite(medians).all():
        raise ValueError("Each detector feature needs a finite median before imputation.")
    filled = original.fillna(medians)
    pd.testing.assert_frame_equal(filled.where(original.notna()), original, check_exact=True)
    assert np.isfinite(filled.to_numpy()).all(), "Detector inputs must be finite after imputation."
    audit = pd.DataFrame({"Missing before": original.isna().sum(), "Median": medians,
                          "Missing after": filled.isna().sum()})
    return filled, audit


def outside(values: pd.Series, lower: float, upper: float) -> pd.Series:
    """Exclude both endpoints when flagging observations outside an interval."""
    return values.lt(lower) | values.gt(upper)


def basket_rules(values: pd.Series) -> tuple[pd.Series, pd.Series, dict[str, float]]:
    """Fit the two univariate rules and retain full-precision bounds for the report."""
    if values.empty or not np.isfinite(values.to_numpy()).all():
        raise ValueError("Basket rules need a nonempty series of finite basket values.")
    mean, sd = values.mean(), values.std(ddof=0)
    q1, q3 = values.quantile([0.25, 0.75], interpolation="linear")
    iqr = q3 - q1
    if not np.isfinite([mean, sd, q1, q3, iqr]).all() or sd <= 0 or iqr <= 0:
        raise ValueError("Basket rules need finite statistics, positive population SD and positive IQR.")
    low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    z_low, z_high = mean - 3 * sd, mean + 3 * sd
    if not np.isfinite([low, high, z_low, z_high]).all():
        raise ValueError("Basket distribution produced a nonfinite threshold.")
    z = (values - mean) / sd
    z_flags = outside(z, -3, 3)
    iqr_flags = outside(values, low, high)
    for lower, upper in ((-3.0, 3.0), (low, high)):
        probe = pd.Series([np.nextafter(lower, -np.inf), lower, upper, np.nextafter(upper, np.inf)])
        np.testing.assert_array_equal(outside(probe, lower, upper), [True, False, False, True])
    np.testing.assert_array_equal(z_flags, z.abs() > 3)
    np.testing.assert_array_equal(iqr_flags, ~values.between(low, high, inclusive="both"))
    stats = {"mean": mean, "sd": sd, "z_low": z_low, "z_high": z_high, "q1": q1,
             "q3": q3, "iqr": iqr, "low": low, "high": high}
    return z_flags, iqr_flags, stats


def isolation_flags(features: pd.DataFrame, contamination: float = 0.01) -> pd.Series:
    """Fit once on the five original-unit features and verify the fitted cutoff."""
    if list(features.columns) != FEATURES or not np.isfinite(features.to_numpy()).all():
        raise ValueError("Isolation Forest requires the five complete numeric features in detector order.")
    model = IsolationForest(contamination=contamination, random_state=42, n_estimators=100, n_jobs=2)
    model.fit(features)
    assert model._n_samples == len(features) and model.n_features_in_ == len(FEATURES)
    np.testing.assert_array_equal(model.feature_names_in_, FEATURES)
    labels = model.predict(features)
    scores = model.decision_function(features)
    assert labels.shape == scores.shape == (len(features),)
    assert np.isin(labels, [-1, 1]).all() and np.isfinite(scores).all()
    flags = labels == -1
    np.testing.assert_array_equal(flags, scores < 0)
    return pd.Series(flags, index=features.index)


def align_truth(order_ids: pd.Index, injected_ids: pd.Index) -> pd.Series:
    """Mark benchmark positives by ID, retaining exactly the detector's evaluation universe."""
    for ids in (order_ids, injected_ids):
        if ids.hasnans or not ids.is_unique:
            raise ValueError("Evaluation requires unique, nonmissing order IDs.")
    return pd.Series(order_ids.isin(injected_ids), dtype=bool, index=order_ids, name="Injected")


def contamination_predictions(features: pd.DataFrame) -> dict[float, pd.Series]:
    """Fit the three prespecified forests on identical rows before opening the truth file."""
    predictions = {}
    for contamination in (0.005, 0.01, 0.02):
        flags = isolation_flags(features, contamination)
        pd.testing.assert_index_equal(flags.index, features.index)
        predictions[contamination] = flags
    return predictions


def score_flags(flags: pd.Series, truth: pd.Series) -> dict[str, int | float]:
    """Count each confusion cell, compute rates and compare with sklearn on ID-aligned orders."""
    if not flags.index.is_unique or not truth.index.is_unique or len(flags) != len(truth):
        raise ValueError("Each detector and truth series must cover the same distinct orders.")
    truth = truth.reindex(flags.index)
    if truth.isna().any() or flags.isna().any() or truth.dtype != bool or flags.dtype != bool:
        raise ValueError("Expected complete Boolean truth and predictions on matching order IDs.")
    tp, fp = int((flags & truth).sum()), int((flags & ~truth).sum())
    fn, tn = int((~flags & truth).sum()), int((~flags & ~truth).sum())
    flagged = int(flags.sum())
    assert tp + fp + fn + tn == len(flags) and tp + fp == flagged and tp + fn == truth.sum()
    precision = tp / flagged if flagged else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
    reference = precision_recall_fscore_support(truth, flags, average="binary", zero_division=0)[:3]
    np.testing.assert_allclose([precision, recall, f1], reference, rtol=0, atol=1e-12)
    return {"Flagged": flagged, "TP": tp, "FP": fp, "FN": fn, "TN": tn,
            "Precision": precision, "Recall": recall, "F1": f1}


def verify_evaluation_example() -> None:
    """Exercise the real scoring path with reordered IDs and an injection outside the universe."""
    orders = pd.Index([20, 10, 50, 40, 30, 60, 70])
    truth = align_truth(orders, pd.Index([30, 10, 60, 20, 99]))
    flags = pd.Series([True, False, False, True, True, False, False], index=orders)
    score = score_flags(flags, truth.sort_index())
    assert [score[key] for key in ("TP", "FP", "FN", "TN")] == [2, 1, 2, 2]
    np.testing.assert_allclose([score["Precision"], score["Recall"], score["F1"]],
                               [2 / 3, 1 / 2, 4 / 7], rtol=0, atol=1e-12)
