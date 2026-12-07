"""Run Part B Stage 1 from the repository root with python -m scripts.partB_eta."""

from pathlib import Path
from typing import Literal
import warnings

import numpy as np
import pandas as pd
from scipy.sparse import issparse
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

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


def evaluate_knn(X: pd.DataFrame, y: pd.Series, counts: dict) -> pd.DataFrame:
    """Return unrounded fold and mean validation errors for reuse in later reporting."""
    folds = list(KFold(n_splits=5, shuffle=True, random_state=42).split(X))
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


def run_task_three(X: pd.DataFrame, y: pd.Series, counts: dict) -> list[str]:
    """Fit training candidates and format the coefficient and validation tables."""
    assert len(X) == len(y) == 9568 and X.index.equals(y.index)
    assert np.isfinite(y).all()
    print(f"Training rows with finite targets: {len(y)}")
    linear = eta_pipeline(counts, LinearRegression(fit_intercept=True)).fit(X, y)
    coefficients = largest_coefficients(linear)
    scores = evaluate_knn(X, y, counts)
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
    return rows


def evaluate_regularisation(X: pd.DataFrame, y: pd.Series, counts: dict) -> tuple:
    """Return the unrounded candidate table, chosen rows and full-training fits."""
    alpha_grid = np.logspace(-4, 2, 9)
    assert len(alpha_grid) == 9 and (alpha_grid > 0).all()
    np.testing.assert_allclose(np.diff(np.log10(alpha_grid)), 0.75)
    folds = list(KFold(n_splits=5, shuffle=True, random_state=42).split(X))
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


def run_task_four(X: pd.DataFrame, y: pd.Series, counts: dict) -> list[str]:
    """Generate Task 4 evidence from training cross-validation and selected refits."""
    scores, selected, fitted = evaluate_regularisation(X, y, counts)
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
    return rows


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


def run_task_five(train: pd.DataFrame, y: pd.Series, counts: dict) -> list[str]:
    """Render the fixed-split diagnostic fits and the two forest rankings."""
    split = eta_validation_split(train, y)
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
        "Tasks 6–8 are pending.", "",
    ]
    print("\n".join(rows))
    return rows


def main() -> None:
    """Report the mean baseline, feature checks and training-only candidate fits."""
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
    train = pd.read_csv("data/train.csv", usecols=INPUTS, skip_blank_lines=False)
    freq_counts = train["restaurant_id"].value_counts().to_dict()
    report.extend([TASK_TWO, "", *verify_training_features(train, freq_counts), ""])
    report.extend(run_task_three(train, train_eta, freq_counts))
    report.extend(run_task_four(train, train_eta, freq_counts))
    report.extend(run_task_five(train, train_eta, freq_counts))
    REPORT_PATH.write_text("\n".join(report), encoding="utf-8")


if __name__ == "__main__":
    main()
