"""Exact raw-margin explanations for the fitted Task 15 XGBoost checkout pipeline."""

import numpy as np
import pandas as pd
import shap
import xgboost
from scipy.sparse import issparse
from scipy.special import expit
from sklearn.pipeline import Pipeline

from src.features import CATEGORICAL, INPUTS, NUMERIC, build_features


NUMERIC_MEANINGS = {
    "items": "basket item count", "order_value_inr": "basket value (INR)",
    "distance_km": "delivery distance (km)", "rider_load": "current rider workload (orders)",
    "promo_used": "promotion used (1 if yes)", "rating": "restaurant rating",
    "avg_prep_min": "historical restaurant preparation time (minutes)",
    "price_tier": "restaurant price tier", "hour": "local checkout hour",
    "peak_hour": "checkout from 19:00 through 21:59 (1 if yes)",
    "hour_sin": "sine of the checkout hour on the 24-hour cycle",
    "hour_cos": "cosine of the checkout hour on the 24-hour cycle",
    "restaurant_frequency": "restaurant order count in the original training split",
    "distance_rain_interaction": "delivery distance (km) multiplied by the rain or heavy-rain indicator",
}


def feature_description(name: str) -> tuple[str, str]:
    """Return the pre-imputation feature and the meaning of its transformed column."""
    family, feature = name.split("__", 1)
    if family == "numeric":
        return feature, NUMERIC_MEANINGS[feature]
    if family == "categorical":
        for field in CATEGORICAL:
            if feature.startswith(field + "_"):
                category = feature.removeprefix(field + "_").replace("_", " ")
                return field, f"{field.replace('_', ' ')} is {category} (1 if yes)"
    raise ValueError(f"Unrecognised transformed checkout feature: {name}")


def transformed_orders(prefix: Pipeline, orders: pd.DataFrame, width: int) -> tuple:
    """Apply only fitted steps, preserving input IDs and the original dense or sparse representation."""
    assert list(orders) == INPUTS and orders.index.is_unique
    engineered = prefix.named_steps["features"].transform(orders)
    pd.testing.assert_index_equal(engineered.index, orders.index)
    assert list(engineered) == NUMERIC + CATEGORICAL and engineered.shape[1] == 19
    matrix = prefix.named_steps["preprocess"].transform(engineered)
    assert matrix.shape == (len(orders), width)
    assert np.isfinite(matrix.data if issparse(matrix) else matrix).all()
    return engineered, matrix


def exact_contributions(explainer: shap.TreeExplainer, matrix) -> tuple[np.ndarray, float]:
    """Require a single finite binary-logistic raw output and one attribution per input column."""
    values = np.asarray(explainer.shap_values(matrix, approximate=False, check_additivity=True))
    base = np.asarray(explainer.expected_value)
    if values.shape == (*matrix.shape, 1) and base.shape == (1,):
        values = values[:, :, 0]  # Explicit singleton output axis.
    if values.shape != matrix.shape or base.shape not in ((), (1,)):
        raise ValueError(f"Expected single-output SHAP for {matrix.shape}, got values {values.shape}, base {base.shape}.")
    if not np.isfinite(values).all() or not np.isfinite(base).all():
        raise ValueError("TreeExplainer produced non-finite contributions or a non-finite base.")
    return values.astype(np.float64, copy=False), float(base.item())


def select_risk_examples(scores: pd.Series) -> tuple[dict, float, bool]:
    """Reserve the extremes first, then pick the remaining order nearest the full-set median."""
    assert scores.index.is_unique and len(scores) >= 3
    ordered = scores.astype(float).sort_index()
    median = float(ordered.median())
    high = ordered.idxmax()
    low = ordered.drop(high).idxmin()
    distances = (ordered - median).abs()
    available = distances.drop([high, low])
    middle = available.idxmin()
    assert ordered.at[high] == ordered.max() and ordered.at[low] == ordered.min()
    assert distances.at[middle] == available.min() and len({high, middle, low}) == 3
    collision = low != ordered.idxmin() or middle != distances.idxmin()
    return {"Highest": high, "Median": middle, "Lowest": low}, median, collision


def local_input_description(name: str, value: float, absent: bool, observed: pd.Series) -> tuple[str, str, str]:
    """Describe both the encoder output and any imputation behind a displayed contribution."""
    field, meaning = feature_description(name)
    display = f"{value:.10g}"
    if field in CATEGORICAL:
        assert value in (0, 1)
        category = name.removeprefix(f"categorical__{field}_").replace("_", " ")
        match = "matching" if value == 1 else "differing from"
        description = f"the {field.replace('_', ' ')} {match} {category}"
    else:
        description = f"a {meaning} of {display}"
    if pd.isna(observed[field]):
        method = "median" if field in NUMERIC else "mode"
        display += f" ({field} missing, training {method} used)"
        description += " after imputation"
    if absent:
        display += " (implicit zero, treated as missing by XGBoost)"
    return display, meaning, description


def explain_cancel_booster(pipeline: Pipeline, train: pd.DataFrame, test: pd.DataFrame,
                          settings: dict, winner: str, threshold: float) -> list[str]:
    """Explain a frozen booster. Neither checkout labels nor the logistic scores enter this analysis."""
    assert shap.__version__ == "0.54.1" and xgboost.__version__ == "3.4.1", "Unexpected SHAP or XGBoost version."
    model = pipeline.named_steps["model"]
    prefix = pipeline[:-1]
    assert prefix.steps[0][1].func is build_features and isinstance(model, xgboost.XGBClassifier)
    prep = prefix.named_steps["preprocess"]
    assert list(prep.feature_names_in_) == NUMERIC + CATEGORICAL
    numeric = prep.named_transformers_["numeric"].named_steps
    categorical = prep.named_transformers_["categorical"].named_steps
    assert list(numeric) == ["impute"] and numeric["impute"].strategy == "median"
    assert categorical["impute"].strategy == "most_frequent"
    assert categorical["encode"].drop is None and categorical["encode"].handle_unknown == "ignore"
    names = pd.Index(prep.get_feature_names_out(), name="Transformed feature")
    assert names.is_unique and len(names) == model.n_features_in_ == 35, f"Unexpected booster columns: {names.tolist()}"
    assert len(train) == 9568 and len(test) == 2392 and train.index.intersection(test.index).empty
    _, training_matrix = transformed_orders(prefix, train, len(names))
    engineered_test, test_matrix = transformed_orders(prefix, test, len(names))

    np.testing.assert_array_equal(model.classes_, [0, 1])
    positive = np.flatnonzero(model.classes_ == 1).item()
    probabilities = pipeline.predict_proba(test)[:, positive]
    assert probabilities.shape == (len(test),) and np.isfinite(probabilities).all()
    assert ((0 <= probabilities) & (probabilities <= 1)).all()
    np.testing.assert_array_equal(model.predict_proba(test_matrix)[:, positive], probabilities)
    margins = model.predict(test_matrix, output_margin=True)
    assert margins.shape == probabilities.shape and np.isfinite(margins).all()
    converted = expit(margins.astype(np.float64))
    np.testing.assert_allclose(converted, probabilities, rtol=0, atol=1e-7)
    probability_error = np.max(np.abs(converted - probabilities))
    scores = pd.Series(probabilities, index=test.index)
    examples, median, collision = select_risk_examples(scores)
    ids = list(examples.values())
    positions = test.index.get_indexer(ids)
    np.testing.assert_array_equal(test.index.take(positions), ids)

    explainer = shap.TreeExplainer(model.get_booster(), model_output="raw",
                                   feature_perturbation="tree_path_dependent")
    global_values, global_base = exact_contributions(explainer, training_matrix)
    importance = pd.Series(np.abs(global_values).mean(axis=0), index=names)
    assert len(importance) == len(names) and np.isfinite(importance).all() and importance.ge(0).all()
    # Stable value sorts retain alphabetical ordering for exact ties, globally and locally.
    strongest = importance.sort_index().sort_values(ascending=False, kind="stable").head(5)
    rows = [
        "## Task 15 — Explanation with SHAP", "",
        f"The explanation model is a separate full-training weighted XGBoost fit (XGBoost {xgboost.__version__}, "
        f"SHAP {shap.__version__}). Its Task 12 settings are `{settings}`; all other estimator settings use "
        "their defaults. The positive-class weight is the ratio of original training negatives to positives.", "",
        f"The shared checkout pipeline produced {training_matrix.shape[0]:,} × {len(names)} training and "
        f"{test_matrix.shape[0]:,} × {len(names)} test matrices from 19 engineered features. Median and mode "
        "imputation and full one-hot encoding were fitted only on training orders. Numeric inputs are unscaled. "
        "Restaurant counts come from training, and rider load assumes a checkout workload snapshot.", "",
        "Exact Tree SHAP uses the fitted booster's tree-path statistics with raw model output and no "
        "held-out background data. The base value is its reference log-odds margin. Each signed attribution "
        "adds to that margin. The sigmoid converts the resulting margin into a model probability.", "",
        f"Across all held-out orders the maximum absolute difference between sigmoid(raw margin) and the "
        f"pipeline's class-1 probability was {probability_error:.10g} (absolute tolerance 1e-7).", "",
        "### Global importance on training orders", "",
        "Each magnitude averages the absolute raw-margin contribution over every original training order. "
        "Ranking uses full precision, with transformed feature name breaking exact ties. It measures "
        "average strength across orders and does not specify a direction.", "",
        "| Rank | Transformed feature | Meaning | Mean absolute SHAP |", "| ---: | --- | --- | ---: |",
    ]
    for rank, (name, strength) in enumerate(strongest.items(), start=1):
        rows.append(f"| {rank} | `{name}` | {feature_description(name)[1]} | {strength:.8f} |")

    local_matrix = test_matrix[positions]
    if issparse(local_matrix):
        local_matrix = local_matrix.tocsr()  # Preserve implicit missing entries for both SHAP and XGBoost.
    values, base = exact_contributions(explainer, local_matrix)
    np.testing.assert_equal(base, global_base)
    actual = model.predict(local_matrix, output_margin=True)
    np.testing.assert_array_equal(actual, margins[positions])
    sums = values.sum(axis=1)
    reconstructed = base + sums
    differences = np.abs(reconstructed - actual)
    np.testing.assert_allclose(reconstructed, actual, rtol=0, atol=1e-4,
                               err_msg=f"Task 15 raw-margin additivity failed for test order IDs {ids}.")
    rows.extend(["", "### Local explanations on held-out orders", "",
                 f"The median of all held-out XGBoost scores was {median:.10f}. Maximum and minimum scores "
                 "reserve their orders first, then the closest remaining score to the median is selected. "
                 "Exact ties use the smallest order ID available. "
                 f"A collision between first-choice IDs occurred: {'yes' if collision else 'no'}.", "",
                 "| Risk example | Order ID | Predicted probability | Base value | Sum of all SHAP values | "
                 "Reconstructed raw margin | Actual raw margin | Absolute difference | Check |",
                 "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |"])
    for i, (risk, order_id) in enumerate(examples.items()):
        rows.append(f"| {risk} | {order_id} | {scores.at[order_id]:.10f} | {base:+.10f} | {sums[i]:+.10f} "
                    f"| {reconstructed[i]:+.10f} | {actual[i]:+.10f} | {differences[i]:.10g} | PASS |")
    rows.extend(["", f"Maximum absolute raw-margin difference: {differences.max():.10g} "
                 "(absolute tolerance 1e-4, relative tolerance zero).", ""])
    for i, (risk, order_id) in enumerate(examples.items()):
        signed = pd.Series(values[i], index=names)
        top = signed.abs().sort_index().sort_values(ascending=False, kind="stable").head(3).index
        rows.extend([f"#### {risk} risk — order {order_id}", "",
                     "| Transformed feature | Estimator input | Meaning | Signed SHAP | Margin direction |",
                     "| --- | --- | --- | ---: | --- |"])
        phrases = []
        for name in top:
            column = names.get_loc(name)
            value = float(local_matrix[i, column])
            absent = False
            if issparse(local_matrix):
                start, stop = local_matrix.indptr[i:i + 2]
                absent = column not in local_matrix.indices[start:stop]
            display, meaning, description = local_input_description(name, value, absent, engineered_test.loc[order_id])
            contribution = signed.at[name]
            direction = "raised" if contribution > 0 else "lowered" if contribution < 0 else "did not change"
            rows.append(f"| `{name}` | {display} | {meaning} | {contribution:+.10f} | {direction} |")
            phrases.append(f"{description} {direction} the score")
        remaining = signed.drop(top).sum()
        rows.extend(["", f"All remaining features summed to {remaining:+.10f} margin units.", "",
                     f"For order {order_id}, " + ", ".join(phrases[:2]) + ", and " + phrases[2]
                     + " relative to the explanation model’s baseline.", ""])
    rows.extend(["These attributions describe the fitted model on synthetic orders. Correlated inputs, "
                 "derived features, individual one-hot indicators and the tree-path reference can influence "
                 "how credit is distributed. Class weighting affects the scores, and live calibration "
                 "has not been established. The explanations provide no causal evidence.", "",
                 f"The selected Stage 2 classifier remains **{winner}** with its verified threshold "
                 f"of {threshold:.2f}. The explanation booster supplies no deployment decisions.", "",
                 "Task 15 checks passed. Task 16 remains pending.", ""])
    print("Fitted XGBoost columns in estimator order:", ", ".join(names))
    return rows
