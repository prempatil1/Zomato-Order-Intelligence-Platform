"""Run Part B Stage 1 from the repository root with python -m scripts.partB_eta."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import issparse

from src.features import ATTRIBUTES, CATEGORICAL, INPUTS, NUMERIC, RESTAURANTS
from src.features import build_features, make_feature_pipeline


TARGET = "delivery_time_min"
REPORT_PATH = Path("reports/partB_eta_model.md")
TASK_TWO = """## Task 2 — Feature engineering and leakage register

The checkout input consists of restaurant ID, order timestamp, city, item count, basket value, distance, current rider load, weather, payment mode and promotion use. The ETA assumes dispatch can supply the current workload snapshot and that payment and promotion choices are known at checkout. The original item count and basket value retain extreme baskets.

| Feature | Definition at prediction time |
| --- | --- |
| cuisine, rating, avg_prep_min, price_tier | Static restaurant attributes from a many-to-one left join. Average preparation time provides a historical proxy. Price tier is a single ordinal numeric feature. Unknown IDs retain missing lookup attributes for imputation. |
| hour, peak_hour | Local order hour and an indicator for hours 19 through 21 inclusive. |
| hour_sin, hour_cos | Sine and cosine of 2π × hour / 24 encode the daily cycle. |
| restaurant_frequency | Number of training orders for the restaurant, with zero for an unseen ID. |
| distance_rain_interaction | Distance in km multiplied by an indicator for rain or heavy rain. A missing distance or weather produces a missing interaction. |
| distance_band | Short through 3 km, medium above 3 through 6 km, long above 6 km. Missing distance retains a missing band. |

### Leakage register

| Excluded direct feature | Reason |
| --- | --- |
| order_id | Identifies an individual order. |
| customer_id | Customer identifier. |
| restaurant_id | Used only for the static lookup and training frequency. |
| order_ts | Used only to derive hour, peak status and cyclical time. |
| prep_time_min | Actual kitchen duration may become known only after checkout. The static restaurant average is available when the estimate is shown. |
| delivery_time_min | Observed regression target. |
| cancelled | Subsequent order outcome and cancellation-classification target. |
| refund_issued | Recorded after the outcome. |
| is_value_outlier (Part A addition) | Diagnostic flag excluded from the estimator allowlist. |

### Preprocessing and verification

The assignment permits counting restaurant IDs once across the full training partition before cross-validation because the counts use no target values. The pipeline carries that dictionary into each transformation, including validation and serving.

Both configurations impute numeric values with training medians and categorical values with training modes. The linear configuration standardises numeric columns and drops the first one-hot category per field. Keeping every dummy would make their sum equal the intercept column, preventing unique coefficient estimates. Trees retain every category and use unscaled numeric values. Both encoders ignore unknown categories.

Full-training fits here serve only to verify features and matrix rank. Later cross-validation must fit fresh imputers, scalers and encoders inside each training fold. Tasks 3–8 are pending."""


def read_target(path: Path) -> pd.Series:
    """Load one observed delivery time per order in the saved Part A split."""
    target = pd.read_csv(path, usecols=[TARGET], skip_blank_lines=False)[TARGET]
    if target.empty:
        raise ValueError(f"{path} contains no orders.")
    if target.isna().any():
        raise ValueError(f"{path} has {target.isna().sum()} missing {TARGET} values.")
    target = pd.to_numeric(target, errors="raise")
    if not np.isfinite(target).all():
        raise ValueError(f"{path} contains a non-finite {TARGET} value.")
    return target


def check_checkout_examples(train: pd.DataFrame, counts: dict) -> pd.DataFrame:
    """Exercise time, weather, distance and unseen values on checkout-only inputs."""
    probe = train[INPUTS].iloc[:5].copy()
    probe["order_ts"] = [f"2026-01-01 {hour}:00:00" for hour in range(18, 23)]
    probe["weather"] = ["clear", "rain", "heavy_rain", None, "rain"]
    probe["distance_km"] = [3, 3.01, 6, 6.01, np.nan]
    probe["city"] = "unseen-city"
    probe["restaurant_id"] = -1
    original, original_counts = probe.copy(), counts.copy()
    engineered = build_features(probe, counts)
    pd.testing.assert_frame_equal(probe, original)
    assert counts == original_counts
    assert engineered.columns.tolist() == NUMERIC + CATEGORICAL
    assert engineered[ATTRIBUTES].isna().all().all()
    assert engineered["restaurant_frequency"].eq(0).all()
    hours = np.arange(18, 23)
    np.testing.assert_array_equal(engineered["hour"], hours)
    np.testing.assert_array_equal(engineered["peak_hour"], [0, 1, 1, 1, 0])
    np.testing.assert_allclose(engineered["hour_sin"], np.sin(hours * np.pi / 12), atol=1e-12)
    np.testing.assert_allclose(engineered["hour_cos"], np.cos(hours * np.pi / 12), atol=1e-12)
    np.testing.assert_allclose(engineered["distance_rain_interaction"], [0, 3.01, 6, np.nan, np.nan])
    assert engineered["distance_band"].iloc[:4].tolist() == ["short", "medium", "medium", "long"]
    assert pd.isna(engineered["distance_band"].iloc[4])
    print(engineered[["hour", "peak_hour", "hour_sin", "hour_cos", "restaurant_frequency",
                      "distance_rain_interaction", "distance_band"]].to_string(index=False))
    print("Checkout input and frequency dictionary preserved. Feature allowlist verified.")
    return probe


def verify_training_features() -> list[str]:
    """Fit disposable training diagnostics and return the computed report rows."""
    train = pd.read_csv("data/train.csv", usecols=INPUTS)
    assert len(train) == 9568, "Unexpected Part A training partition size."
    freq_counts = train["restaurant_id"].value_counts().to_dict()
    total = sum(freq_counts.values())
    assert total == len(train)
    lookup_ids = pd.read_csv(RESTAURANTS, usecols=["restaurant_id"])["restaurant_id"]
    unmatched = int((~train["restaurant_id"].isin(lookup_ids)).sum())
    assert unmatched == 0, "Some training orders lack a restaurant match."
    features = build_features(train, freq_counts)
    pd.testing.assert_frame_equal(features[["items", "order_value_inr", "distance_km"]],
                                  train[["items", "order_value_inr", "distance_km"]])
    rows = [f"Training rows before/after join: {len(train):,}/{len(features):,}. "
            f"Unmatched: {unmatched}. Frequency dictionary: {len(freq_counts)} IDs, {total:,} orders."]
    probe = check_checkout_examples(train, freq_counts)
    for family in ("linear", "tree"):
        pipeline = make_feature_pipeline(freq_counts, family)
        X = pipeline.fit_transform(train)
        if issparse(X):
            X = X.toarray()
        names = pipeline.named_steps["preprocess"].get_feature_names_out()
        assert X.shape == (len(train), len(names)) and np.isfinite(X).all()
        sample = pipeline.transform(probe)
        if issparse(sample):
            sample = sample.toarray()
        assert sample.shape == (len(probe), len(names)) and np.isfinite(sample).all()
        rows.extend(["", f"{family.title()} matrix: {X.shape[0]:,} rows × {X.shape[1]} features. "
                     f"All entries finite, including the {len(probe)} unseen-category checkout examples."])
        print(f"{family.title()} output columns:", ", ".join(names))
        if family == "linear":
            rank = np.linalg.matrix_rank(np.column_stack([np.ones(len(X)), X]))
            expected_rank = X.shape[1] + 1
            print(f"Linear rank with intercept: {rank} (expected {expected_rank})")
            assert rank == expected_rank, "Linear design matrix is rank deficient."
            rows.extend(["", f"Linear rank including intercept: {rank} (expected {expected_rank})."])
    print("\n".join(rows))
    return rows


def main() -> None:
    """Evaluate the mean baseline and verify training-only ETA preprocessing."""
    train_eta = read_target(Path("data/train.csv"))
    test_eta = read_target(Path("data/test.csv"))
    training_mean = train_eta.mean()
    # Subtracting one scalar applies the same prediction to every test order.
    baseline_rmse = np.sqrt(((test_eta - training_mean) ** 2).mean())
    maximum_rmse = 0.70 * baseline_rmse

    metrics = [
        ("Training orders", f"{len(train_eta):,}"),
        ("Test orders", f"{len(test_eta):,}"),
        ("Training mean ETA (minutes)", f"{training_mean:.6f}"),
        ("Baseline test RMSE (minutes)", f"{baseline_rmse:.6f}"),
        ("Maximum acceptable final test RMSE (minutes)", f"{maximum_rmse:.6f}"),
    ]
    report = [
        "# Part B Stage 1 — Delivery-time regression",
        "",
        "## Task 1 — Problem framing and mean baseline",
        "",
        "Customers need a reliable delivery estimate when they place an order. "
        "This supervised regression task predicts the continuous target "
        "`delivery_time_min`, the actual delivery duration in minutes.",
        "",
        "The baseline predicts the mean observed duration in the training split "
        "for every held-out order. Root mean squared error (RMSE) is the square "
        "root of the average squared difference between actual and predicted "
        "delivery times. It measures error in minutes and gives larger misses "
        "more weight.",
        "",
        "| Measure | Value |",
        "| --- | ---: |",
    ]
    for label, value in metrics:
        print(f"{label}: {value}")
        report.append(f"| {label} | {value} |")
    report.extend([
        "",
        "Success requires at least a 30% reduction in test RMSE on the same "
        "orders. The maximum acceptable final RMSE is 0.70 times the unrounded "
        "baseline RMSE. The test score is for reporting only. Model selection "
        "and tuning use training data exclusively.",
        "",
    ])
    report.extend([TASK_TWO, "", *verify_training_features(), ""])
    REPORT_PATH.write_text("\n".join(report), encoding="utf-8")


if __name__ == "__main__":
    main()
