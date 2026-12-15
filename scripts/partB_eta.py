"""Run Part B Stage 1 from the repository root with python -m scripts.partB_eta."""

from dataclasses import dataclass
import hashlib
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal
import warnings

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import issparse
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GridSearchCV, KFold, RandomizedSearchCV, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.utils.validation import check_is_fitted
from xgboost import XGBRegressor

from src.features import ATTRIBUTES, CATEGORICAL, INPUTS, NUMERIC, RESTAURANTS
from src.features import build_features, make_feature_pipeline


TARGET = "delivery_time_min"
TRAIN_PATH = Path("data/train.csv")
TRAIN_SHA256 = "6562cc15e32b27fb224cf0a0f5969257d14c6c5bbd044721afbdfeaa6167a411"
REPORT_PATH = Path("reports/partB_eta_model.md")
MODEL_PATH = Path("models/eta_pipeline.joblib")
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

Full-training fits here serve only to verify features and matrix rank. Later cross-validation must fit fresh imputers, scalers and encoders inside each training fold."""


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


def verify_training_features(train: pd.DataFrame, freq_counts: dict) -> list[str]:
    """Fit disposable training diagnostics and return the computed report rows."""
    assert len(train) == 9568, "Unexpected Part A training partition size."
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


def eta_pipeline(
    counts: dict,
    estimator: LinearRegression | KNeighborsRegressor | Ridge | Lasso | ElasticNet | RandomForestRegressor | XGBRegressor,
    family: Literal["linear", "tree"] = "linear",
) -> Pipeline:
    """Give each estimator a fresh copy of the Task 2 preprocessing steps."""
    pipeline = make_feature_pipeline(counts, family)
    pipeline.steps.append(("model", estimator))
    return pipeline


def categorical_contrasts(linear: Pipeline) -> dict:
    """Map fitted dummy names to their field, category and omitted reference."""
    preprocess = linear.named_steps["preprocess"]
    encoder = preprocess.named_transformers_["categorical"].named_steps["encode"]
    # Encoder outputs follow field order, skipping the dropped level in each field.
    contrasts = {}
    for field, levels, dropped in zip(CATEGORICAL, encoder.categories_, encoder.drop_idx_, strict=True):
        for index, level in enumerate(levels):
            if index != dropped:
                contrasts[f"categorical__{field}_{level}"] = (field, level, levels[dropped])
    return contrasts


def largest_coefficients(linear: Pipeline) -> pd.DataFrame:
    """Pair fitted weights with transformed names and the encoder's reference levels."""
    names = linear.named_steps["preprocess"].get_feature_names_out()
    weights = linear.named_steps["model"].coef_
    assert weights.shape == names.shape and np.isfinite(weights).all()
    print(f"LinearRegression fitted: {len(weights)} coefficients for {len(names)} features.")
    contrasts = categorical_contrasts(linear)

    indices = np.argsort(-np.abs(weights), kind="stable")[:3]
    np.testing.assert_array_equal(np.abs(weights[indices]), np.sort(np.abs(weights))[-3:][::-1])
    rows = []
    for index in indices:
        name, weight = names[index], weights[index]
        if name.startswith("numeric__"):
            feature = name.removeprefix("numeric__")
            change = f"a one-training-standard-deviation increase in {feature}"
        else:
            field, level, reference = contrasts[name]
            change = f"{field} = {level} compared with the omitted category {reference}"
        rows.append((name, weight, abs(weight),
                     f"Predicted ETA changes by {weight:+.6f} minutes for {change}."))
    return pd.DataFrame(rows, columns=["Transformed feature", "Coefficient", "Magnitude", "Interpretation"])


def evaluate_knn(X: pd.DataFrame, y: pd.Series, counts: dict, folds: list) -> pd.DataFrame:
    """Return unrounded fold and mean validation errors for reuse in later reporting."""
    records = []
    for k in range(3, 32, 2):
        candidate = eta_pipeline(counts, KNeighborsRegressor(n_neighbors=k))
        errors = -cross_val_score(candidate, X, y, cv=folds,
                                  scoring="neg_root_mean_squared_error", error_score="raise")
        assert errors.shape == (5,) and np.isfinite(errors).all() and (errors >= 0).all()
        records.append({"k": k, "fold_rmse": errors, "mean_rmse": errors.mean()})
    assert len(records) == 15
    print(f"Evaluated {len(records)} candidates on the same {len(folds)} folds.")
    return pd.DataFrame(records)


def run_task_three(X: pd.DataFrame, y: pd.Series, counts: dict, folds: list) -> tuple:
    """Fit training candidates and format the coefficient and validation tables."""
    assert len(X) == len(y) == 9568 and X.index.equals(y.index)
    assert np.isfinite(y).all()
    print(f"Training rows with finite targets: {len(y)}")
    linear = eta_pipeline(counts, LinearRegression(fit_intercept=True)).fit(X, y)
    coefficients = largest_coefficients(linear)
    scores = evaluate_knn(X, y, counts, folds)
    best = scores.sort_values(["mean_rmse", "k"]).iloc[0]
    k = int(best["k"])
    assert k == scores.loc[scores["mean_rmse"].eq(scores["mean_rmse"].min()), "k"].min()
    fitted = eta_pipeline(counts, KNeighborsRegressor(n_neighbors=k)).fit(X, y)
    assert fitted.named_steps["model"].n_samples_fit_ == len(X)
    print(f"Selected KNN fitted on {len(X)} orders. Pipeline steps for both estimators:",
          list(fitted.named_steps))
    rows = [
        "## Task 3 — Linear and distance-based models", "",
        "Ordinary least squares fits an intercept and feature weights on all training orders "
        "by minimizing squared ETA errors. The table ranks weights by absolute magnitude. "
        "Interpretations hold the other transformed features fixed and describe model predictions.", "",
        coefficients.to_markdown(index=False, floatfmt=".6f"), "",
        "KNN predicts by averaging the ETAs of the k nearest training orders. Scaling numeric "
        "features limits the influence of their measurement units on distance. Each candidate "
        "uses identical shuffled five-fold splits (seed 42). Each fold fits the complete "
        "pipeline on four folds and scores the fifth. The table averages the five validation "
        "RMSEs in minutes after reversing the sign of the scikit-learn scores.", "",
        scores[["k", "mean_rmse"]].rename(columns={"mean_rmse": "Mean CV RMSE (minutes)"})
        .to_markdown(index=False, floatfmt=(".0f", ".6f")), "",
        f"The lowest unrounded mean CV RMSE selects k = {k} "
        f"({best['mean_rmse']:.6f} minutes). Exact ties favour the smaller k. "
        "The selected KNN was refitted on the full training partition as a candidate.", "",
    ]
    print("\n".join(rows))
    return rows, scores


def evaluate_regularisation(X: pd.DataFrame, y: pd.Series, counts: dict, folds: list) -> tuple:
    """Return the unrounded candidate table, chosen rows and full-training fits."""
    alpha_grid = np.logspace(-4, 2, 9)
    assert len(alpha_grid) == 9 and (alpha_grid > 0).all()
    np.testing.assert_allclose(np.diff(np.log10(alpha_grid)), 0.75)
    models = {
        "Ridge": Ridge(fit_intercept=True),
        "Lasso": Lasso(fit_intercept=True, max_iter=50_000),
        "ElasticNet": ElasticNet(fit_intercept=True, l1_ratio=0.5, max_iter=50_000),
    }
    records = []
    fitted = {}
    # Stop before publishing scores if a solver reports failure to converge.
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        for name, model in models.items():
            for alpha in alpha_grid:
                candidate = eta_pipeline(counts, clone(model).set_params(alpha=alpha))
                errors = -cross_val_score(candidate, X, y, cv=folds,
                                          scoring="neg_root_mean_squared_error", error_score="raise")
                assert errors.shape == (5,) and np.isfinite(errors).all() and (errors >= 0).all()
                records.append({
                    "model": name, "alpha": alpha,
                    **{f"fold_{i}": error for i, error in enumerate(errors, 1)},
                    "mean_rmse": errors.mean(), "std_rmse": errors.std(ddof=0),
                })
        scores = pd.DataFrame(records)
        assert len(scores) == 27 and not scores.duplicated(["model", "alpha"]).any()
        selected = scores.sort_values(["mean_rmse", "alpha"]).drop_duplicates("model")
        print(f"Verified {len(scores)} configurations on {len(folds)} shared training folds.")
        for row in selected.itertuples(index=False):
            group = scores.loc[scores.model.eq(row.model)]
            assert row.mean_rmse == group.mean_rmse.min()
            assert row.alpha == group.loc[group.mean_rmse.eq(row.mean_rmse), "alpha"].min()
            pipeline = eta_pipeline(counts, clone(models[row.model]).set_params(alpha=row.alpha))
            fitted[row.model] = pipeline.fit(X, y)
            assert np.isfinite(pipeline.named_steps["model"].coef_).all()
            print(f"{row.model} fitted on {len(X)} training orders with finite coefficients. "
                  f"Pipeline steps: {list(pipeline.named_steps)}")
    return scores, selected, fitted


def lasso_zero_summary(pipeline: Pipeline) -> list[str]:
    """Explain each exactly zero fitted weight using its transformed feature name."""
    names = pipeline.named_steps["preprocess"].get_feature_names_out()
    coefficients = pipeline.named_steps["model"].coef_
    assert coefficients.shape == names.shape and np.isfinite(coefficients).all()
    zero_mask = coefficients == 0.0
    zeros = names[zero_mask]
    nonzero = np.count_nonzero(coefficients)
    assert len(zeros) + nonzero == len(names)
    rows = [f"Of {len(names)} transformed features, the selected Lasso gives "
            f"{len(zeros)} exactly zero coefficients and {nonzero} nonzero coefficients."]
    contrasts = categorical_contrasts(pipeline)
    if len(zeros):
        rows.extend(["", "| Zeroed feature | Interpretation |", "| --- | --- |"])
    for name in zeros:
        if name.startswith("numeric__"):
            meaning = "This numerical feature contributes zero to the selected linear prediction."
        else:
            field, level, baseline = contrasts[name]
            meaning = (f"For {field}, {level} has the same coefficient contribution as the "
                       f"omitted category {baseline}, holding other transformed features fixed.")
        rows.append(f"| `{name}` | {meaning} |")
    return rows


def run_task_four(X: pd.DataFrame, y: pd.Series, counts: dict, folds: list) -> tuple:
    """Generate Task 4 evidence from training cross-validation and selected refits."""
    scores, selected, fitted = evaluate_regularisation(X, y, counts, folds)
    rows = [
        "## Task 4 — Regularisation", "",
        "Alpha controls the penalty on coefficient size. Ridge penalises squared weights (L2). "
        "Lasso penalises absolute weights (L1). ElasticNet mixes both penalties with a fixed "
        "L1 ratio of 0.5 so the search varies only the overall strength.", "",
        "Each family uses nine logarithmically spaced strengths from 0.0001 to 100. "
        "Every candidate uses the same five shuffled training folds (seed 42). Within each "
        "fold the complete pipeline fits preprocessing and regression on the training portion. "
        "The table gives validation RMSE in minutes for each fold, its arithmetic mean and "
        "the population standard deviation across folds.", "",
        scores.to_markdown(index=False, floatfmt=".10g"), "",
        "Each family is refitted on all training orders at its lowest unrounded mean RMSE. "
        "An exact tie favours the smaller alpha.", "",
        selected[["model", "alpha", "mean_rmse"]].to_markdown(index=False, floatfmt=".10g"), "",
        *lasso_zero_summary(fitted["Lasso"]), "",
        "The L1 penalty has a corner at zero. A range of small improvements in data fit "
        "can be outweighed by the penalty for moving a weight away from zero, so the optimum "
        "can be exactly zero. The smooth L2 penalty has zero slope at zero and generally "
        "shrinks weights gradually.", "",
    ]
    print("\n".join(rows))
    return rows, scores, fitted


def eta_validation_split(train: pd.DataFrame, y: pd.Series) -> tuple:
    """Keep the original CSV row indices when splitting inputs and targets together."""
    assert train.index.is_unique and train.index.equals(y.index)
    fit, valid, y_fit, y_valid = train_test_split(train, y, test_size=0.2, random_state=42)
    assert (len(train), len(fit), len(valid)) == (9568, 7654, 1914)
    assert fit.index.intersection(valid.index).empty
    assert fit.index.union(valid.index).sort_values().equals(train.index.sort_values())
    pd.testing.assert_series_equal(y_fit, y.loc[fit.index])
    pd.testing.assert_series_equal(y_valid, y.loc[valid.index])
    print(f"Verified {len(train)} aligned training orders split into {len(fit)} fitting "
          f"and {len(valid)} validation rows with disjoint indices and complete coverage.")
    return fit, valid, y_fit, y_valid


def fit_eta_ensembles(fit, valid, y_fit, y_valid, counts) -> tuple:
    """Return both raw-input pipelines, their shared-split metrics and boosting diagnostics."""
    forest = eta_pipeline(counts, RandomForestRegressor(
        n_estimators=200, min_samples_leaf=10, bootstrap=True, oob_score=True,
        random_state=42, n_jobs=-1,
    ), family="tree").fit(fit, y_fit)
    rf = forest.named_steps["model"]
    assert rf.oob_prediction_.shape == y_fit.shape and np.isfinite(rf.oob_prediction_).all()
    np.testing.assert_allclose(rf.oob_score_, r2_score(y_fit, rf.oob_prediction_))
    rf_predictions = forest.predict(valid)

    # eval_set bypasses sklearn pipeline transformations, so prepare both matrices here.
    prefix = make_feature_pipeline(counts, "tree")
    fit_matrix = prefix.fit_transform(fit)
    valid_matrix = prefix.transform(valid)
    assert fit_matrix.shape[1] == valid_matrix.shape[1]
    assert issparse(fit_matrix) == issparse(valid_matrix)
    for matrix in (fit_matrix, valid_matrix):
        values = matrix.data if issparse(matrix) else matrix
        assert np.issubdtype(values.dtype, np.number) and np.isfinite(values).all()
    booster = XGBRegressor(
        n_estimators=1000, learning_rate=0.05, max_depth=4, objective="reg:squarederror",
        eval_metric="rmse", early_stopping_rounds=20, tree_method="hist", device="cpu",
        random_state=42,
    )
    booster.fit(fit_matrix, y_fit, eval_set=[(valid_matrix, y_valid)], verbose=False)
    history = np.asarray(booster.evals_result()["validation_0"]["rmse"])
    rounds = booster.get_booster().num_boosted_rounds()
    best = booster.best_iteration
    assert np.isfinite(history).all() and 0 <= best < rounds == len(history) <= booster.n_estimators
    np.testing.assert_allclose(booster.best_score, history.min())
    np.testing.assert_allclose(booster.best_score, history[best])
    xgb_predictions = booster.predict(valid_matrix, iteration_range=(0, best + 1))
    prefix.steps.append(("model", booster))
    np.testing.assert_allclose(prefix.predict(valid), xgb_predictions, rtol=1e-7, atol=1e-7)

    metrics = pd.DataFrame([
        {"model": name, "validation_r2": r2_score(y_valid, predictions),
         "validation_rmse_min": root_mean_squared_error(y_valid, predictions)}
        for name, predictions in [("Random Forest", rf_predictions), ("XGBoost", xgb_predictions)]
    ])
    assert np.isfinite(metrics[["validation_r2", "validation_rmse_min"]]).all().all()
    np.testing.assert_allclose(metrics.iloc[1]["validation_rmse_min"], booster.best_score, rtol=1e-5)
    for pipeline in (forest, prefix):
        assert pipeline.named_steps["features"].kw_args["freq_counts"] == counts
    print(f"Verified both tree pipelines use the full-training counts ({sum(counts.values())} "
          f"orders) and share {len(valid)} validation rows. Best-round predictions agree.")
    return forest, prefix, metrics


def forest_importances(forest: Pipeline, valid: pd.DataFrame, y_valid: pd.Series) -> tuple:
    """Rank impurity reductions and validation RMSE increases on matching columns."""
    rf = forest.named_steps["model"]
    names = forest.named_steps["preprocess"].get_feature_names_out()
    matrix = forest[:-1].transform(valid)
    if issparse(matrix):
        matrix = matrix.toarray()
    permutation = permutation_importance(rf, matrix, y_valid, scoring="neg_root_mean_squared_error",
                                         n_repeats=10, random_state=42)
    assert matrix.shape[1] == rf.n_features_in_ == len(names)
    assert rf.feature_importances_.shape == names.shape
    assert permutation.importances.shape == (len(names), 10)
    impurity = pd.DataFrame({"feature": names, "impurity_importance": rf.feature_importances_})
    shuffled = pd.DataFrame({"feature": names, "mean_increase_min": permutation.importances_mean,
                             "std_min": permutation.importances_std})
    assert np.isfinite(impurity.iloc[:, 1:]).all().all() and np.isfinite(shuffled.iloc[:, 1:]).all().all()
    top_impurity = impurity.nlargest(5, "impurity_importance")
    top_shuffled = shuffled.nlargest(5, "mean_increase_min")
    assert len(top_impurity) == len(top_shuffled) == 5
    assert top_impurity.impurity_importance.is_monotonic_decreasing
    assert top_shuffled.mean_increase_min.is_monotonic_decreasing
    print(f"Verified both importance rankings across {len(names)} transformed columns.")
    return top_impurity, top_shuffled


def run_task_five(train: pd.DataFrame, split: tuple, counts: dict) -> tuple:
    """Render the fixed-split diagnostic fits and the two forest rankings."""
    fit, valid, _, y_valid = split
    forest, xgb, metrics = fit_eta_ensembles(*split, counts)
    impurity, permutation = forest_importances(forest, valid, y_valid)
    rf, booster = forest.named_steps["model"], xgb.named_steps["model"]
    rounds = booster.get_booster().num_boosted_rounds()
    gap = rf.oob_score_ - metrics.iloc[0]["validation_r2"]
    rows = [
        "## Task 5 — Tree ensembles", "",
        f"A seed-42 unstratified 80/20 split of {len(train):,} training orders supplies "
        f"{len(fit):,} fitting and {len(valid):,} shared validation orders. Each tree prefix "
        "learns its imputations and full one-hot encoding from the fitting rows. Restaurant "
        "frequencies come from the original training partition. Task 5 uses training orders exclusively.", "",
        f"The initial forest averages {rf.n_estimators} bootstrap trees (minimum leaf size "
        f"{rf.min_samples_leaf}, seed 42, all CPU cores). Each tree samples fitting rows with "
        "replacement. Each order's out-of-bag (OOB) prediction averages the trees whose samples "
        "omitted it. R² measures the fraction of variation explained relative to a mean prediction. "
        f"OOB R² is {rf.oob_score_:.6f} and validation R² is {metrics.iloc[0]['validation_r2']:.6f} "
        f"(OOB minus validation {gap:+.6f}). OOB rows contributed to fitting preprocessing, "
        "so the separate validation rows also check generalisation of the preprocessing step.", "",
        "XGBoost adds trees sequentially to reduce squared error. The initial CPU histogram model "
        f"uses depth {booster.max_depth}, learning rate {booster.learning_rate} and seed 42. "
        f"It monitors RMSE on the transformed validation rows with patience {booster.early_stopping_rounds} "
        f"and a budget of {booster.n_estimators} rounds. Best iteration {booster.best_iteration} "
        f"(zero-based) uses {booster.best_iteration + 1} rounds and gives validation RMSE "
        f"{booster.best_score:.6f} minutes. Training ran for {rounds} rounds. "
        f"Stopped before the budget: {rounds < booster.n_estimators}. "
        "Validation predictions use the best iteration.", "",
        metrics.to_markdown(index=False, floatfmt=".6f"), "",
        "### Top five forest features by impurity reduction", "",
        "Each value is the feature's share of impurity reduction across forest splits.", "",
        impurity.to_markdown(index=False, floatfmt=".6f"), "",
        "### Top five forest features by permutation importance", "",
        "Each validation column is shuffled individually ten times (seed 42). The mean and "
        "standard deviation describe the signed increase in RMSE in minutes across repeats.", "",
        permutation.to_markdown(index=False, floatfmt=".6f"), "",
        "Rankings can differ because impurity importance favours high-cardinality features with "
        "many possible splits, while correlated features can substitute for a shuffled column.", "",
    ]
    print("\n".join(rows))
    return rows, forest, xgb, metrics


LOG_PATH = Path("experiments/experiment_log.csv")
LOG_COLUMNS = ["run_id", "model", "data_version", "params_json", "cv_rmse_mean",
               "cv_rmse_std", "val_rmse", "test_rmse", "test_mae", "test_r2", "notes"]
RF_GRID = {"model__n_estimators": [100, 200], "model__max_depth": [8, None],
           "model__min_samples_leaf": [5, 10]}
XGB_SPACE = {"model__n_estimators": [100, 150, 200, 300], "model__max_depth": [2, 3, 4, 5],
             "model__learning_rate": [0.03, 0.05, 0.1], "model__subsample": [0.8, 1.0],
             "model__colsample_bytree": [0.8, 1.0]}


@dataclass
class Experiment:
    """One reproducible estimator configuration and its training-only evidence."""
    run_id: str
    pipeline: Pipeline
    notes: str
    errors: np.ndarray | None = None
    validation: float | None = None
    eligible: bool = True


def fixed_round_pipeline(diagnostic: Pipeline) -> Pipeline:
    """Clone the XGBoost pipeline, replacing its stopping rule with a fixed budget."""
    rounds = diagnostic.named_steps["model"].best_iteration + 1
    return clone(diagnostic).set_params(model__early_stopping_rounds=None,
                                        model__n_estimators=rounds, model__n_jobs=2,
                                        model__subsample=1.0, model__colsample_bytree=1.0)


def search_experiments(train, y, folds, forest, fixed_xgb) -> list[Experiment]:
    """Keep each search candidate and its five actual validation-fold errors."""
    settings = dict(cv=folds, scoring="neg_root_mean_squared_error", error_score="raise",
                    refit=False, n_jobs=1)
    searches = [
        ("RF_GRID", 8, GridSearchCV(clone(forest).set_params(model__n_jobs=2), RF_GRID, **settings)),
        ("XGB_RANDOM", 20, RandomizedSearchCV(fixed_xgb, XGB_SPACE, n_iter=20,
                                             random_state=42, **settings)),
    ]
    experiments = []
    for label, expected, search in searches:
        estimator = search.estimator.named_steps["model"]
        if isinstance(estimator, XGBRegressor):
            assert estimator.early_stopping_rounds is None and estimator.callbacks is None
        search.fit(train, y)
        result = search.cv_results_
        assert len({json.dumps(p, sort_keys=True) for p in result["params"]}) == expected
        for i, params in enumerate(result["params"]):
            errors = -np.array([result[f"split{j}_test_score"][i] for j in range(5)])
            assert np.isfinite(errors).all() and (errors >= 0).all()
            np.testing.assert_allclose(errors.mean(), -result["mean_test_score"][i])
            np.testing.assert_allclose(errors.std(), result["std_test_score"][i])
            candidate = clone(search.estimator).set_params(**params)
            experiments.append(Experiment(f"{label}_{i + 1:02}", candidate, label, errors))
        print(f"{label}: verified {expected} distinct candidates on five shared folds.")
    return experiments


def collect_experiments(train, y, counts, folds, knn, penalties, reg_fits,
                        forest, diagnostic, ensemble_metrics) -> list[Experiment]:
    """Combine prior fold evidence, search results and the Task 5 validation fits."""
    baseline = Pipeline([("model", DummyRegressor(strategy="mean"))])
    runs = [Experiment("BASELINE", baseline, "Mean of fitting targets. Reference only.", eligible=False),
            Experiment("LINEAR", eta_pipeline(counts, LinearRegression()), "Task 3 linear regression.")]
    for row in knn.itertuples(index=False):
        runs.append(Experiment(f"KNN_{row.k:02}", eta_pipeline(counts, KNeighborsRegressor(row.k)),
                               "Task 3 neighbourhood search.", row.fold_rmse))
    for i, row in enumerate(penalties.to_dict("records"), 1):
        candidate = clone(reg_fits[row["model"]]).set_params(model__alpha=row["alpha"])
        errors = np.array([row[f"fold_{j}"] for j in range(1, 6)])
        runs.append(Experiment(f"{row['model']}_{i:02}", candidate, "Task 4 penalty search.", errors))

    validations = ensemble_metrics.set_index("model")["validation_rmse_min"]
    booster = diagnostic.named_steps["model"]
    runs.append(Experiment("XGB_EARLY_STOP", diagnostic,
                           f"Validation-only early stopping. CV unavailable because folds lack an eval_set. "
                           f"best_iteration={booster.best_iteration}, rounds trained="
                           f"{booster.get_booster().num_boosted_rounds()}.",
                           validation=validations["XGBoost"], eligible=False))
    fixed = fixed_round_pipeline(diagnostic)
    searches = search_experiments(train, y, folds, forest, fixed)
    fixed_note = ("Round count comes from Task 5 training-validation early stopping. "
                  "CV therefore includes post-selection optimism.")
    found_fixed = False
    found_forest = False
    for run in searches:
        model = run.pipeline.named_steps["model"]
        if isinstance(model, RandomForestRegressor):
            initial = forest.named_steps["model"]
            if all(getattr(model, p.removeprefix("model__")) ==
                   getattr(initial, p.removeprefix("model__")) for p in RF_GRID):
                run.validation = validations["Random Forest"]
                run.notes += ". Also Task 5 initial forest. Shared grid CV and Task 5 validation score."
                found_forest = True
        elif all(getattr(model, p.removeprefix("model__")) ==
                 getattr(fixed.named_steps["model"], p.removeprefix("model__")) for p in XGB_SPACE):
            run.notes += ". Also Task 5 fixed-round counterpart. " + fixed_note
            found_fixed = True
    assert found_forest, "Initial forest must be represented in its exhaustive grid."
    if not found_fixed:
        runs.append(Experiment("XGB_FIXED", fixed, fixed_note))
    return runs + searches


def experiment_record(run, train, y, folds, split, version) -> dict:
    """Fill missing training evidence and encode one row in the log schema."""
    fit, valid, y_fit, y_valid = split
    model = run.pipeline.named_steps["model"]
    diagnostic = run.run_id == "XGB_EARLY_STOP"
    if isinstance(model, XGBRegressor) and not diagnostic:
        assert model.early_stopping_rounds is None and model.callbacks is None
    errors = run.errors
    if errors is None and not diagnostic:
        errors = -cross_val_score(run.pipeline, train, y, cv=folds,
                                  scoring="neg_root_mean_squared_error", error_score="raise")
    if errors is not None:
        assert errors.shape == (5,) and np.isfinite(errors).all() and (errors >= 0).all()
    val_rmse = run.validation
    if val_rmse is None:
        validation_fit = clone(run.pipeline).fit(fit, y_fit)
        val_rmse = root_mean_squared_error(y_valid, validation_fit.predict(valid))
    assert np.isfinite(val_rmse) and val_rmse >= 0
    tree = isinstance(model, (RandomForestRegressor, XGBRegressor))
    family = "tree" if tree else "linear"
    if isinstance(model, DummyRegressor):
        family = "target mean only"
    # XGBoost defaults its missing-value sentinel to NaN, which JSON cannot encode.
    params = model.get_params(deep=False)
    if isinstance(model, XGBRegressor) and np.isnan(params["missing"]):
        params["missing"] = "NaN"
    return dict(run_id=run.run_id, model=type(model).__name__, data_version=version,
                params_json=json.dumps({"preprocessing": family, "estimator": params},
                                       sort_keys=True, allow_nan=False),
                cv_rmse_mean=None if errors is None else errors.mean(),
                cv_rmse_std=None if errors is None else errors.std(), val_rmse=val_rmse,
                test_rmse=None, test_mae=None, test_r2=None, notes=run.notes)


def verify_prior_report(rows: list[str]) -> None:
    """Compare regenerated numerical tables and key summaries to the saved Tasks 1–5."""
    if not REPORT_PATH.exists():
        return
    saved = REPORT_PATH.read_text(encoding="utf-8").split("## Task 6")[0]
    prefixes = ("|", "Training rows before/after", "Linear matrix:", "Tree matrix:",
                "Linear rank including", "The lowest unrounded", "Of ", "The initial forest",
                "XGBoost adds trees")
    number = r"(?<![\w.])[+-]?\d+(?:,\d{3})*(?:\.\d+)?(?:[eE][+-]?\d+)?"

    def values(lines):
        return [float(token.replace(",", "")) for line in lines if line.startswith(prefixes)
                for token in re.findall(number, line)]

    np.testing.assert_allclose(values("\n".join(rows).splitlines()), values(saved.splitlines()),
                               rtol=1e-5, atol=1e-6,
                               err_msg="Earlier ETA report metrics differ from the saved checkpoint.")
    print("Verified Tasks 1–5 numerical tables and summaries against the saved report.")


def check_training_provenance() -> None:
    """Check the frozen file and any existing log before fitting even a diagnostic pipeline."""
    guidance = "Use a Git clone with the CRLF checkout rules in .gitattributes."
    if not TRAIN_PATH.is_file():
        raise FileNotFoundError(f"Missing {TRAIN_PATH}. {guidance}")
    digest = hashlib.sha256(TRAIN_PATH.read_bytes()).hexdigest()
    if digest != TRAIN_SHA256:
        raise ValueError(f"{TRAIN_PATH} raw SHA-256 mismatch. Expected {TRAIN_SHA256}, got {digest}. {guidance}")

    if not LOG_PATH.exists():
        return  # The first experiment run creates the log.
    try:
        saved = pd.read_csv(LOG_PATH, dtype=str, keep_default_na=False, skip_blank_lines=False)
    except ValueError as exc:
        raise ValueError(f"Cannot parse {LOG_PATH} to verify data_version. {guidance}") from exc
    if saved.empty or "data_version" not in saved or not saved["data_version"].eq(digest).all():
        raise ValueError(f"Every {LOG_PATH} record must have data_version equal to {digest}. {guidance}")


def run_task_six(train, y, folds, split, runs, baseline_rmse) -> tuple:
    """Freeze the CV winner, evaluate it once, and return evidence for later tasks."""
    version = hashlib.sha256(TRAIN_PATH.read_bytes()).hexdigest()
    assert re.fullmatch(r"[0-9a-f]{64}", version)
    records = [experiment_record(run, train, y, folds, split, version) for run in runs]
    frame = pd.DataFrame(records)
    candidates = frame[frame.run_id.isin([r.run_id for r in runs if r.eligible])]
    ranked = candidates.sort_values(["cv_rmse_mean", "run_id"])
    winner = ranked.iloc[0]
    template = next(r.pipeline for r in runs if r.run_id == winner.run_id)
    final_pipeline = clone(template).fit(train, y)

    test = pd.read_csv("data/test.csv", usecols=[*INPUTS, TARGET], skip_blank_lines=False)
    assert len(test) == 2392 and np.isfinite(test[TARGET]).all()
    predictions = final_pipeline.predict(test[INPUTS])
    assert predictions.shape == (len(test),) and np.isfinite(predictions).all()
    final = winner.to_dict()
    final.update(run_id="FINAL", notes=f"Full-training refit of {winner.run_id}.",
                 test_rmse=root_mean_squared_error(test[TARGET], predictions),
                 test_mae=mean_absolute_error(test[TARGET], predictions),
                 test_r2=r2_score(test[TARGET], predictions))
    log = pd.DataFrame([*records, final])
    assert list(log.columns) == LOG_COLUMNS and len(log) >= 12 and log.run_id.is_unique
    assert log.data_version.eq(version).all() and all(isinstance(json.loads(s), dict) for s in log.params_json)
    is_final = log.run_id.eq("FINAL")
    test_cols = ["test_rmse", "test_mae", "test_r2"]
    assert is_final.sum() == 1 and log.loc[~is_final, test_cols].isna().all().all()
    assert np.isfinite(log.loc[is_final, test_cols].to_numpy(dtype=float)).all()
    assert final["val_rmse"] == winner.val_rmse
    assert len(log) == 75, "Unexpected number of ETA experiment records."
    if LOG_PATH.exists():
        checkpoint = pd.read_csv(LOG_PATH, float_precision="round_trip")
        pd.testing.assert_frame_equal(
            log.reset_index(drop=True), checkpoint, check_dtype=False,
            check_exact=False, rtol=1e-7, atol=1e-9, obj="Task 6 experiment checkpoint",
        )
        print("Experiment configuration set and FINAL metrics match the saved Task 6 checkpoint "
              "within the existing numerical tolerance.")
    print(f"Verified {len(log)} experiment rows with the required schema and exclusive FINAL test metrics.")
    LOG_PATH.parent.mkdir(exist_ok=True)
    log.to_csv(LOG_PATH, index=False, encoding="utf-8", lineterminator="\r\n")

    reduction = 100 * (1 - final["test_rmse"] / baseline_rmse)
    passed = final["test_rmse"] <= 0.70 * baseline_rmse
    columns = ["run_id", "model", "cv_rmse_mean", "cv_rmse_std", "val_rmse"]
    search_best = [ranked[ranked.run_id.str.startswith(label)].iloc[0]
                   for label in ("RF_GRID_", "XGB_RANDOM_")]
    rows = [
        "## Task 6 — Validation, tuning and experiment tracking", "",
        "Every ordinary configuration uses the same five shuffled training folds (seed 42). "
        "Imputation, encoding and scaling where applicable are fitted inside each fold. "
        "The target-free restaurant counts follow the full-training exception in Task 2. "
        "Each validation RMSE comes from the shared 7,654/1,914 fitting and validation split.", "",
        f"GridSearchCV exhausts all eight forest combinations in `{RF_GRID}`. "
        f"RandomizedSearchCV samples 20 distinct XGBoost combinations from `{XGB_SPACE}` "
        "with seed 42. Searches run sequential fits with two estimator workers. "
        "Early stopping requires a separate evaluation set, so all CV boosters use fixed rounds. "
        "The counterpart using Task 5's best round count inherits that validation choice.", "",
        "Best configuration from each search (RMSE in minutes)", "",
        pd.DataFrame(search_best)[columns + ["params_json"]].to_markdown(index=False, floatfmt=".8g"), "",
        "Best ordinary configuration per model family", "",
        ranked.drop_duplicates("model")[columns].to_markdown(index=False, floatfmt=".8g"), "",
        f"The [experiment log](../experiments/experiment_log.csv) contains {len(log)} runs "
        f"for training-file SHA-256 `{version}`. Its columns are `{', '.join(LOG_COLUMNS)}`. "
        "Shared configurations carry their procedure names in the notes. The baseline is a reference "
        "and the early-stopping diagnostic has only a validation score.", "",
        f"Selection used the lowest unrounded mean CV RMSE with run ID ordering for exact ties. "
        f"The winner was `{winner.run_id}` with parameters `{winner.params_json}`. "
        "Searching and ranking on the same folds can favour configurations with optimistic CV scores. "
        "The winner was fixed and refitted on all training orders before predicting held-out ETAs.", "",
        log.loc[is_final, columns + test_cols].to_markdown(index=False, floatfmt=".10g"), "",
        f"Test RMSE reduction relative to the training-mean baseline: {reduction:.6f}%. "
        f"Minimum 30% reduction: {'PASS' if passed else 'FAIL'}.", "",
    ]
    print("\n".join(rows))
    return rows, final_pipeline, test, pd.Series(predictions, index=test.index), final, winner.run_id


def segment_errors(residuals: pd.Series, labels: pd.Series, order: list,
                   include_spread: bool) -> pd.DataFrame:
    """Summarise a partition and reconcile its order-weighted MSE with overall MSE."""
    assert labels.index.equals(residuals.index) and labels.notna().all()
    assert set(labels.unique()) == set(order)
    groups = residuals.groupby(labels, observed=True)
    table = groups.size().reindex(order).to_frame("orders")
    assert table.orders.gt(0).all() and table.orders.sum() == len(residuals)
    mse = residuals.pow(2).groupby(labels, observed=True).mean().reindex(order)
    table["rmse_min"] = np.sqrt(mse)
    if include_spread:
        assert table.orders.ge(2).all()
        table["residual_sd_min"] = groups.std(ddof=1).reindex(order)
    assert np.isfinite(table.to_numpy()).all() and table.ge(0).all().all()
    np.testing.assert_allclose(np.average(table.rmse_min ** 2, weights=table.orders),
                               (residuals ** 2).mean(), rtol=1e-12)
    return table


def run_task_seven(test: pd.DataFrame, predictions: pd.Series, final: dict) -> list[str]:
    """Describe held-out errors using Task 6 predictions in their original row order."""
    actual = test[TARGET]
    assert actual.index.is_unique and predictions.index.equals(actual.index)
    assert predictions.shape == actual.shape == (2392,)
    assert np.isfinite(actual).all() and np.isfinite(predictions).all()
    residuals = actual - predictions
    assert np.isfinite(residuals).all()
    rmse, mae = np.sqrt((residuals ** 2).mean()), residuals.abs().mean()
    np.testing.assert_allclose([rmse, mae], [final["test_rmse"], final["test_mae"]], rtol=1e-12)
    cities = segment_errors(residuals, test.city, ["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"], False)
    distance = test.distance_km
    present = distance.dropna()
    assert np.isfinite(present).all() and present.gt(0).all()
    bands = ["short", "medium", "long"]
    # Right-closed intervals partition positive distances; NaN stays outside all three.
    band = pd.cut(distance, [0, 3, 6, np.inf], labels=bands)
    assert band.isna().equals(distance.isna())
    band = band.cat.add_categories(["distance missing"]).fillna("distance missing").rename("segment")
    distances = segment_errors(residuals, band, [*bands, "distance missing"], True)
    missing = int(distances.loc["distance missing", "orders"])
    assert missing == distance.isna().sum()
    short, medium, long = distances.loc[bands, "residual_sd_min"]
    if short < medium < long:
        pattern = "Error spread increases from short through medium to long trips. Wider ETA ranges may be appropriate for longer trips."
    elif short > medium > long:
        pattern = "Error spread decreases across the observed bands. The shorter trips show greater uncertainty and may warrant wider ETA ranges."
    else:
        pattern = "The three spreads show no strict increasing or decreasing pattern. These bands give little basis for progressively widening ETA ranges with distance."
    worst_city = cities.rmse_min.idxmax()
    worst_band = distances.rmse_min.idxmax()
    worst = pd.concat([cities.rmse_min, distances.rmse_min])
    least = worst.idxmax()
    rows = [
        "## Task 7 — Residual and segment analysis", "",
        f"This analysis reuses the selected model's predictions for all {len(test):,} held-out "
        "orders. Residual equals actual minus predicted delivery time. A positive residual means "
        "the ETA underestimated delivery time and a negative one means it overestimated it.", "",
        f"Mean residual is {residuals.mean():+.4f} minutes and residual standard deviation is "
        f"{residuals.std(ddof=1):.4f} minutes. All residual standard deviations use the sample "
        "formula (ddof=1). A mean near zero can conceal large individual errors of opposite signs.", "",
        f"On these synthetic orders, estimates are off by {mae:.4f} minutes on average in "
        f"absolute terms. RMSE is {rmse:.4f} minutes and gives larger errors more weight.", "",
        cities.to_markdown(floatfmt=".4f"), "",
        "Bands use original order distances in km. Short covers (0, 3], medium covers (3, 6], "
        "and long covers distances above 6. Missing distances form a separate group.", "",
        distances.to_markdown(floatfmt=".4f"), "",
        f"The {missing} orders missing distance {'match' if missing == 91 else 'differ from'} "
        "the reference count of 91. " + pattern, "",
        f"The highest city RMSE is {cities.loc[worst_city, 'rmse_min']:.4f} minutes in {worst_city}. "
        f"The highest distance-group RMSE is {distances.loc[worst_band, 'rmse_min']:.4f} "
        f"minutes for {worst_band} orders.", "",
        "### Model limitations", "",
        f"Among the reported segments, estimates are least reliable for {least} orders "
        f"(RMSE {worst[least]:.4f} minutes). These synthetic orders provide limited evidence "
        "about how accurately the model would handle delays in live delivery operations.", "",
    ]
    if REPORT_PATH.exists():
        saved = REPORT_PATH.read_text(encoding="utf-8")
        _, heading, section = saved.partition(rows[0])
        if heading:
            # Compare the published precision of each metric, including the segment labels/order.
            prior = section.partition("## Task 8")[0].strip()
            prior = prior.removesuffix("Task 8 remains pending.").rstrip()
            assert prior.split() == "\n".join(rows[1:]).split(), "Task 7 differs from the saved report."
            print("Task 7 segment tables and residual summaries match the saved report.")
    print(f"Verified {len(test)} aligned targets and predictions, FINAL RMSE and MAE, "
          "complete city and distance coverage, and both weighted MSE reconciliations.")
    print("\n".join(rows))
    return rows


def verify_eta_pipeline(pipeline: Pipeline, freq_counts: dict, final: dict) -> int:
    """Check the fitted checkout-to-ETA path against its training counts and FINAL record."""
    assert isinstance(pipeline, Pipeline) and list(pipeline.named_steps) == ["features", "preprocess", "model"]
    features, preprocess, model = (step for _, step in pipeline.steps)
    assert isinstance(features, FunctionTransformer) and features.func is build_features, "Wrong checkout transformer."
    assert features.kw_args == {"freq_counts": freq_counts}, "Training restaurant frequencies differ."
    assert isinstance(preprocess, ColumnTransformer), "Missing checkout preprocessing."
    check_is_fitted(preprocess)
    check_is_fitted(model)
    assert final["run_id"] == "FINAL" and type(model).__name__ == final["model"], "Wrong final estimator."
    config = json.loads(final["params_json"])
    params = model.get_params(deep=False)
    if isinstance(model, XGBRegressor) and np.isnan(params["missing"]):
        params["missing"] = "NaN"  # Same JSON representation as the experiment log.
    assert params == config["estimator"], "Estimator parameters differ from FINAL."
    linear = config["preprocessing"] == "linear"
    assert config["preprocessing"] in ("linear", "tree")
    numeric = preprocess.named_transformers_["numeric"]
    encoder = preprocess.named_transformers_["categorical"].named_steps["encode"]
    assert ("scale" in numeric.named_steps) == linear and encoder.drop == ("first" if linear else None)
    width = len(preprocess.get_feature_names_out())
    assert width == model.n_features_in_, "Preprocessing width differs from fitted estimator input."
    if isinstance(model, Lasso):
        assert model.coef_.shape == (width,), "Expected one fitted Lasso coefficient per output feature."
    return width


def run_task_eight(pipeline: Pipeline, test: pd.DataFrame, predictions: pd.Series,
                   final: dict, winner_id: str, freq_counts: dict) -> list[str]:
    """Publish the fitted FINAL pipeline only after a trusted five-order round trip."""
    width = verify_eta_pipeline(pipeline, freq_counts, final)
    assert test.index.is_unique and predictions.index.equals(test.index), "Test predictions are misaligned."
    checkout = test.iloc[:5].loc[:, INPUTS]
    expected = predictions.loc[checkout.index].to_numpy()
    assert len(checkout) == 5 and expected.shape == (5,) and np.isfinite(expected).all()

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    # Stage on the same volume so a failed dump or reload leaves the previous model intact.
    with TemporaryDirectory(dir=MODEL_PATH.parent) as directory:
        staged = Path(directory) / MODEL_PATH.name
        joblib.dump(pipeline, staged, compress=3)
        assert staged.is_file(), "joblib did not produce a model file."
        size = staged.stat().st_size
        assert 0 < size < 25_000_000, f"Model size {size:,} bytes is outside the permitted range."
        digest = hashlib.sha256(staged.read_bytes()).hexdigest()
        assert re.fullmatch(r"[0-9a-f]{64}", digest), "Invalid model SHA-256."
        reloaded = joblib.load(staged)
        reloaded_width = verify_eta_pipeline(reloaded, freq_counts, final)
        assert reloaded_width == width
        actual = reloaded.predict(checkout)
        assert actual.shape == (5,) and np.isfinite(actual).all(), "Expected five finite reloaded ETAs."
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-9, err_msg="Reloaded ETAs differ.")
        staged.replace(MODEL_PATH)

    assert MODEL_PATH.stat().st_size == size and hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest() == digest
    differences = np.abs(actual - expected)
    table = pd.DataFrame({"Test row index": checkout.index, "Original ETA (min)": expected,
                          "Reloaded ETA (min)": actual, "Absolute difference (min)": differences})
    rows = [
        "## Task 8 — Artefact", "",
        f"The saved file contains the complete fitted {final['model']} pipeline from experiment "
        f"`{winner_id}` that produced the FINAL predictions. Its estimator parameters match the FINAL log entry.", "",
        f"Artefact: `{MODEL_PATH.as_posix()}`. Joblib compression level: 3. "
        f"File size: {size:,} bytes ({size / 1_000_000:.6f} decimal MB). Under 25,000,000 bytes: PASS.", "",
        f"SHA-256 of the published model file: `{digest}`.", "",
        f"The first step is a FunctionTransformer calling `src.features.build_features` with frequencies "
        f"for {len(freq_counts):,} restaurants across {sum(freq_counts.values()):,} training orders. "
        f"The fitted ColumnTransformer supplies {width} features to the fitted {final['model']} estimator.", "",
        "The reloaded pipeline predicted the first five original unimputed test orders using only the "
        "Task 2 checkout fields. Each row is paired with its indexed prediction from Task 6.", "",
        table.to_markdown(index=False, floatfmt=(".0f", ".12f", ".12f", ".12g")), "",
        f"Maximum absolute difference: {differences.max():.12g} minutes. "
        "Five finite predictions agree within absolute tolerance 1e-9 minutes and relative tolerance zero: PASS.", "",
        "Inference requires the importable `src/features.py` module and its repository-relative lookup "
        "`data/restaurants.csv`. Restaurant frequencies travel inside the model. Never recompute them "
        "from a batch of requests.", "",
        "**Never load a model file from an untrusted source.** Joblib uses pickle-based serialization, "
        "which can execute code during loading. The hash identifies the bytes produced by this run.", "",
    ]
    print("\n".join(rows))
    return rows


def main() -> None:
    """Reproduce the ETA experiments, residual analysis, verified artefact and report."""
    check_training_provenance()
    train_eta = read_target(TRAIN_PATH)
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
    train = pd.read_csv(TRAIN_PATH, usecols=INPUTS, skip_blank_lines=False)
    freq_counts = train["restaurant_id"].value_counts().to_dict()
    assert len(freq_counts) == train["restaurant_id"].nunique() and sum(freq_counts.values()) == len(train)
    report.extend([TASK_TWO, "", *verify_training_features(train, freq_counts), ""])
    folds = list(KFold(n_splits=5, shuffle=True, random_state=42).split(train))
    split = eta_validation_split(train, train_eta)
    three, knn = run_task_three(train, train_eta, freq_counts, folds)
    four, penalties, reg_fits = run_task_four(train, train_eta, freq_counts, folds)
    five, forest, diagnostic, metrics = run_task_five(train, split, freq_counts)
    report.extend([*three, *four, *five])
    verify_prior_report(report)
    runs = collect_experiments(train, train_eta, freq_counts, folds, knn, penalties, reg_fits,
                               forest, diagnostic, metrics)
    six, final_pipeline, test, predictions, final, winner_id = run_task_six(
        train, train_eta, folds, split, runs, baseline_rmse
    )
    report.extend(six)
    report.extend(run_task_seven(test, predictions, final))
    report.extend(run_task_eight(final_pipeline, test, predictions, final, winner_id, freq_counts))
    if final["test_rmse"] <= maximum_rmse:
        report.extend(["Part B Stage 1 verification is complete. The FINAL model meets the ETA success criterion.", ""])
    contents = "\n".join(report)
    with TemporaryDirectory(dir=REPORT_PATH.parent) as directory:
        staged_report = Path(directory) / REPORT_PATH.name
        staged_report.write_text(contents, encoding="utf-8")
        assert staged_report.read_text(encoding="utf-8") == contents, "Incomplete ETA report."
        staged_report.replace(REPORT_PATH)
    print(f"Regenerated {REPORT_PATH} through Task 8.")


if __name__ == "__main__":
    main()
