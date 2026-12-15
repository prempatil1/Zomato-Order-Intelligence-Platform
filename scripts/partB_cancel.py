"""Run cancellation-risk Tasks 9–16 from the repository root with python -m scripts.partB_cancel."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import warnings

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbalancedPipeline
from scipy.sparse import issparse
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix, f1_score, precision_score,
    recall_score, roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.utils.class_weight import compute_class_weight
from sklearn.utils.validation import check_is_fitted
from xgboost import XGBClassifier

from src.cancel_explanations import explain_cancel_booster
from src.features import CATEGORICAL, INPUTS, NUMERIC, build_features, make_feature_pipeline
from src.thresholds import DECISION_RULE, cancellation_flags


TRAIN_PATH = Path("data/train.csv")
TEST_PATH = Path("data/test.csv")
REPORT_PATH = Path("reports/partB_cancel_risk.md")
THRESHOLD_PATH = Path("models/cancel_threshold.json")
MODEL_PATH = Path("models/cancel_pipeline.joblib")
FN_COST_INR = 120
FP_COST_INR = 15
TRAIN_SHA256 = "6562cc15e32b27fb224cf0a0f5969257d14c6c5bbd044721afbdfeaa6167a411"
DIAGNOSTIC_ONLY = ("refund_issued", "delivery_time_min")
LEAKAGE_REGISTER = """### Order-time leakage register

| Column | Decision for cancellation prediction | Reason |
| --- | --- | --- |
| `refund_issued` | Exclude | The refund decision follows the order outcome and the generator uses cancellation to assign it. |
| `delivery_time_min` | Exclude | The actual duration is observed after checkout. An ETA shown at checkout is a separate estimate. |
| `prep_time_min` | Exclude | The kitchen has yet to complete preparation. The static restaurant average `avg_prep_min` is an available historical proxy. |
| `cancelled` | Target only | This is the outcome the classifier must predict. |
| `order_id`, `customer_id` | Exclude | These identify an order or customer. The audit uses order ID only to align rows. |
| `restaurant_id` | Derivation only | Use it for the static restaurant lookup and training-derived order frequency. |
| `order_ts` | Derivation only | Extract the hour, peak-hour indicator and cyclical hour features. |
| `is_value_outlier` | Exclude | Part A created this basket-value flag for its audit. |
| `rider_load` | Retain conditionally | Scoring assumes dispatch can supply the current workload snapshot at checkout. Live availability is unverified. |
| `payment_mode`, `promo_used` | Retain | The customer’s payment and promotion choices are known at checkout. |"""


@dataclass(frozen=True)
class ClassBalance:
    total: int
    negative: int
    positive: int
    negative_rate: float
    positive_rate: float


def read_labels(path: Path) -> pd.Series:
    """Read targets in file order, retaining order IDs as the index for integrity checks."""
    orders = pd.read_csv(path, usecols=["order_id", "cancelled"], skip_blank_lines=False)
    ids = orders["order_id"]
    assert ids.notna().all() and ids.is_unique, f"{path} contains missing or duplicate order IDs."
    labels = orders.set_index("order_id")["cancelled"]
    assert labels.notna().all(), f"{path} contains missing cancellation targets."
    observed = set(labels.unique())
    assert observed == {0, 1}, f"{path} requires both binary labels 0 and 1. Found {observed}."
    return labels


def summarize_classes(labels: pd.Series) -> ClassBalance:
    """Count each class and calculate its share of all orders in this partition."""
    total = len(labels)
    negative = int(labels.eq(0).sum())
    positive = int(labels.eq(1).sum())
    assert total > 0 and negative + positive == total, "Class counts must cover every order."
    balance = ClassBalance(total, negative, positive, negative / total, positive / total)
    np.testing.assert_allclose(balance.negative_rate + balance.positive_rate, 1, rtol=0, atol=1e-12)
    return balance


def dummy_accuracy(train: pd.Series, test: pd.Series, test_balance: ClassBalance) -> float:
    """Evaluate the fixed class-zero prediction on the original held-out labels."""
    dummy = DummyClassifier(strategy="constant", constant=0)
    dummy.fit(np.zeros((len(train), 1)), train)
    predictions = dummy.predict(np.zeros((len(test), 1)))
    assert predictions.shape == (len(test),) and np.all(predictions == 0), "Expected one zero per test order."
    accuracy = float(accuracy_score(test, predictions))
    np.testing.assert_allclose(accuracy, test_balance.negative_rate, rtol=0, atol=1e-12)
    return accuracy


def constant_score_ap(labels: pd.Series, training_rate: float, balance: ClassBalance) -> float:
    """Give every order the training prevalence as its score and verify average precision."""
    scores = np.full(len(labels), training_rate)
    ap = float(average_precision_score(labels, scores, pos_label=1))
    np.testing.assert_allclose(ap, balance.positive_rate, rtol=0, atol=1e-12)
    return ap


def read_audit_orders(path: Path, labels: pd.Series) -> pd.DataFrame:
    """Read the diagnostic fields and verify every order ID and target against Task 9."""
    orders = pd.read_csv(path, usecols=["order_id", *INPUTS, *DIAGNOSTIC_ONLY, "cancelled"],
                         index_col="order_id", skip_blank_lines=False)
    pd.testing.assert_series_equal(orders["cancelled"], labels)
    return orders


def checkout_inputs(orders: pd.DataFrame) -> pd.DataFrame:
    """Select the raw Stage 1 checkout contract for legitimate cancellation pipelines."""
    return orders.loc[:, INPUTS]


def build_diagnostic_features(orders: pd.DataFrame, freq_counts: dict) -> pd.DataFrame:
    """Task 10 only: append the two aligned outcome fields to a fresh checkout feature frame."""
    features = build_features(checkout_inputs(orders), freq_counts)
    pd.testing.assert_index_equal(features.index, orders.index)
    return pd.concat([features, orders.loc[:, list(DIAGNOSTIC_ONLY)]], axis=1)


def verify_checkout_contract(sample: pd.DataFrame, freq_counts: dict) -> tuple[int, int]:
    """Check both shared preprocessing designs and exercise the transformers without fitting."""
    allowed = NUMERIC + CATEGORICAL
    excluded = {"order_id", "customer_id", "prep_time_min", "cancelled", "is_value_outlier", *DIAGNOSTIC_ONLY}
    assert excluded.isdisjoint(INPUTS), "Prohibited field in raw checkout inputs."
    assert excluded.union({"restaurant_id", "order_ts"}).isdisjoint(allowed), "Prohibited estimator input."
    for family in ("linear", "tree"):
        prefix = make_feature_pipeline(freq_counts, family)
        feature_step = prefix.steps[0][1]
        assert isinstance(feature_step, FunctionTransformer) and feature_step.func is build_features
        assert feature_step.kw_args == {"freq_counts": freq_counts}
        preprocess = prefix.named_steps["preprocess"]
        selectors = {name: cols for name, _, cols in preprocess.transformers}
        assert selectors == {"numeric": NUMERIC, "categorical": CATEGORICAL} and preprocess.remainder == "drop"

    # Use the real feature builder with checkout-only, outcome-enriched and altered rows.
    expected = build_features(checkout_inputs(sample), freq_counts)
    pd.testing.assert_index_equal(expected.index, sample.index)
    assert list(expected) == allowed
    changed = sample.assign(refund_issued=1 - sample["refund_issued"],
                            delivery_time_min=sample["delivery_time_min"] + 1000,
                            cancelled=1 - sample["cancelled"])
    for probe in (sample, changed):
        pd.testing.assert_frame_equal(build_features(probe, freq_counts), expected, check_exact=True)
    diagnostic = build_diagnostic_features(sample, freq_counts)
    assert list(diagnostic) == [*allowed, *DIAGNOSTIC_ONLY]
    pd.testing.assert_frame_equal(diagnostic[allowed], expected, check_exact=True)
    pd.testing.assert_frame_equal(diagnostic[list(DIAGNOSTIC_ONLY)], sample[list(DIAGNOSTIC_ONLY)])
    return expected.shape[1], diagnostic.shape[1]


def run_leakage_audit(train: pd.DataFrame, test: pd.DataFrame, train_labels: pd.Series,
                      test_labels: pd.Series, freq_counts: dict) -> list[str]:
    """Fit one disposable diagnostic and return its reporting evidence, never the fitted model."""
    total = sum(freq_counts.values())
    assert len(freq_counts) == 240 and total == len(train), "Unexpected training restaurant coverage."
    sample = train.iloc[:8]
    legitimate_width, diagnostic_width = verify_checkout_contract(sample, freq_counts)

    # This is a fresh linear prefix. Give it a private numeric selector and feature transformer.
    diagnostic = make_feature_pipeline(freq_counts, "linear")
    diagnostic.set_params(features=FunctionTransformer(build_diagnostic_features, kw_args={"freq_counts": freq_counts}))
    preprocess = diagnostic.named_steps["preprocess"]
    preprocess.set_params(transformers=[
        (name, transformer, [*columns, *DIAGNOSTIC_ONLY] if name == "numeric" else list(columns))
        for name, transformer, columns in preprocess.transformers
    ])
    diagnostic.steps.append(("model", LogisticRegression()))
    columns = [*INPUTS, *DIAGNOSTIC_ONLY]
    with warnings.catch_warnings():
        # Surface a failed default fit, without retrying or selecting settings on the test set.
        warnings.simplefilter("error", ConvergenceWarning)
        diagnostic.fit(train.loc[:, columns], train_labels)

    model = diagnostic.named_steps["model"]
    fitted_columns = list(preprocess.feature_names_in_)
    assert fitted_columns == [*NUMERIC, *CATEGORICAL, *DIAGNOSTIC_ONLY], "Unexpected diagnostic predictors."
    scaler = preprocess.named_transformers_["numeric"].named_steps["scale"]
    assert scaler.n_samples_seen_ == len(train), "Diagnostic scaler did not see the training row count."
    positive = np.flatnonzero(model.classes_ == 1)
    assert positive.size == 1 and set(test_labels.unique()) == {0, 1}
    scores = diagnostic.predict_proba(test.loc[:, columns])[:, positive.item()]
    assert scores.shape == (len(test_labels),) and np.isfinite(scores).all()
    assert ((0 <= scores) & (scores <= 1)).all(), "Invalid positive-class probabilities."
    probabilities = pd.Series(scores, index=test.index)
    pd.testing.assert_index_equal(probabilities.index, test_labels.index)
    auc = roc_auc_score(test_labels, probabilities)
    assert np.isfinite(auc) and 0 <= auc <= 1
    # Compare at the published six-decimal precision. The report below uses the calculated AUC.
    np.testing.assert_allclose(auc, 0.997729, rtol=0, atol=0.5e-6, err_msg="Task 10 AUC checkpoint differs.")
    print("Regenerated Task 10 diagnostic AUC matches the verified reporting checkpoint.")
    return [
        "## Task 10 — Leakage audit with evidence", "",
        f"**Diagnostic test ROC-AUC: {auc:.6f}.** One default logistic regression was fitted on "
        f"{len(train):,} original training orders. Its class-1 probabilities ranked {len(test):,} "
        "held-out orders. All probabilities were finite, within [0, 1] and aligned to the Task 9 "
        f"targets by order ID. The fit completed in {model.n_iter_.max()} solver iterations "
        "without a convergence warning.", "",
        "The diagnostic adds `refund_issued` and `delivery_time_min` to the Stage 1 checkout features. "
        "The training pipeline uses median imputation and scaling for numeric inputs, and mode imputation "
        "and first-category-dropped one-hot encoding for categorical inputs. The encoder ignores unknown "
        f"categories. All fitted transformations use only the original training partition. The fitted "
        f"numeric scaler recorded {scaler.n_samples_seen_:,} rows.", "",
        "The synthetic generator gives every cancelled order a refund flag of 1 and draws that flag "
        "with 1% probability for other orders. The flag therefore reveals information about the outcome. "
        "Actual delivery duration is measured after checkout. An ETA is an estimate available earlier "
        "and is outside this experiment. Even a high held-out score with these fields cannot establish "
        "checkout performance. This diagnostic is invalid for deployment and excluded from model "
        "selection, cross-validation comparisons, threshold selection, persistence, explanations and serving.", "",
        LEAKAGE_REGISTER, "",
        "### Verified checkout contract", "",
        f"The training-only frequency dictionary covers {len(freq_counts):,} restaurant IDs and {total:,} orders. "
        "These fixed counts are reused for test orders and future requests.", "",
        f"The {legitimate_width} legitimate engineered columns are "
        + ", ".join(f"`{name}`" for name in NUMERIC + CATEGORICAL) + ". "
        f"The diagnostic has {diagnostic_width} engineered columns. Only the two post-outcome fields "
        "were added. Both legitimate preprocessing selectors exclude them, and every predictor set excludes "
        "`cancelled`.", "",
        f"On the first {len(sample)} training rows, adding, removing or altering the refund, observed "
        "duration and cancellation columns left the legitimate features identical, including order ID "
        "alignment. The diagnostic also reproduced every legitimate feature on those rows.", "",
        "Task 11 uses the shared checkout pipeline for the first legitimate logistic regressions. "
        "In subsequent cross-validation, fit imputation, scaling and encoding inside each training fold.", "",
        "Task 10 checks passed.", "",
    ]


def training_weight_table(labels: pd.Series) -> pd.DataFrame:
    """Verify each per-order weight against sklearn and reconcile the two class totals."""
    counts = labels.value_counts().sort_index()
    np.testing.assert_array_equal(counts.index, [0, 1])
    weights = len(labels) / (len(counts) * counts)
    reference = compute_class_weight("balanced", classes=counts.index.to_numpy(), y=labels)
    np.testing.assert_allclose(weights, reference, rtol=0, atol=1e-12)
    np.testing.assert_allclose(counts * weights, len(labels) / 2, rtol=0, atol=1e-12)
    return pd.DataFrame({"Class label": counts.index, "Training orders": counts.to_numpy(),
                         "Default weight": 1, "Balanced weight": weights.to_numpy()})


def fit_checkout_logistic(model: LogisticRegression, inputs: pd.DataFrame, labels: pd.Series,
                          freq_counts: dict) -> Pipeline:
    """Fit a fresh checkout pipeline and verify its learned features, scaler and coefficients."""
    pd.testing.assert_index_equal(inputs.index, labels.index)
    assert list(inputs) == INPUTS
    pipeline = make_feature_pipeline(freq_counts, "linear")
    pipeline.steps.append(("model", model))
    first = pipeline.steps[0][1]
    assert isinstance(first, FunctionTransformer) and first.func is build_features
    assert first.kw_args == {"freq_counts": freq_counts}
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        pipeline.fit(inputs, labels)

    preprocess = pipeline.named_steps["preprocess"]
    assert list(preprocess.feature_names_in_) == NUMERIC + CATEGORICAL and preprocess.n_features_in_ == 19
    scaler = preprocess.named_transformers_["numeric"].named_steps["scale"]
    assert scaler.n_samples_seen_ == len(labels), "Unexpected training size in checkout scaler."
    width = len(preprocess.get_feature_names_out())
    assert width == 30, f"Expected 30 transformed checkout features from the verified split, found {width}."
    np.testing.assert_array_equal(model.classes_, [0, 1])
    assert model.coef_.shape == (1, width) and model.intercept_.shape == (1,)
    assert np.isfinite(model.coef_).all() and np.isfinite(model.intercept_).all()
    return pipeline


def predict_checkout_classes(pipeline: Pipeline, inputs: pd.DataFrame, labels: pd.Series) -> pd.DataFrame:
    """Keep predictions and both class probabilities indexed by their original order IDs."""
    pd.testing.assert_index_equal(inputs.index, labels.index)
    predicted = pipeline.predict(inputs)
    probabilities = pipeline.predict_proba(inputs)
    classes = pipeline.named_steps["model"].classes_
    assert predicted.shape == (len(labels),) and np.isin(predicted, [0, 1]).all()
    assert probabilities.shape == (len(labels), 2) and np.isfinite(probabilities).all()
    assert ((0 <= probabilities) & (probabilities <= 1)).all()
    # Tree boosters can return float32 scores; preserve the original float64 check for logistic fits.
    tolerance = max(1e-12, np.finfo(probabilities.dtype).eps)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1, rtol=0, atol=tolerance)
    np.testing.assert_array_equal(classes, [0, 1])
    # Class-labelled columns explicitly map predict_proba's order to cancellation labels.
    by_class = pd.DataFrame(probabilities, index=inputs.index, columns=classes)
    # Binary logistic regression breaks an exact tie in favour of classes_[0].
    if isinstance(pipeline.named_steps["model"], LogisticRegression):
        np.testing.assert_array_equal(predicted, np.where(by_class[1] > 0.5, 1, classes[0]))
    return pd.DataFrame({"P(0)": by_class[0], "P(1)": by_class[1], "Predicted": predicted},
                        index=inputs.index)


def evaluate_binary(labels: pd.Series, predicted: pd.Series) -> tuple[np.ndarray, pd.DataFrame]:
    """Verify a binary confusion matrix and independently calculate its positive-class metrics."""
    pd.testing.assert_index_equal(labels.index, predicted.index)
    assert labels.index.is_unique and set(labels.unique()) == {0, 1} and predicted.isin([0, 1]).all()
    matrix = confusion_matrix(labels, predicted, labels=[0, 1])
    assert matrix.shape == (2, 2) and np.issubdtype(matrix.dtype, np.integer) and (matrix >= 0).all()
    tn, fp, fn, tp = matrix.ravel()
    assert matrix.sum() == len(labels)
    assert tn + fp == labels.eq(0).sum() and fn + tp == labels.eq(1).sum()
    for actual in (0, 1):
        for decision in (0, 1):
            assert matrix[actual, decision] == (labels.eq(actual) & predicted.eq(decision)).sum()

    # Match sklearn's zero_division=0 convention whenever a denominator vanishes.
    manual = np.array([tp / (tp + fp) if tp + fp else 0.0,
                       tp / (tp + fn) if tp + fn else 0.0,
                       2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0])
    library = np.array([metric(labels, predicted, pos_label=1, zero_division=0)
                        for metric in (precision_score, recall_score, f1_score)])
    np.testing.assert_allclose(manual, library, rtol=0, atol=1e-12)
    evidence = pd.DataFrame({"Metric": ["Precision", "Recall", "F1"], "Manual": manual,
                             "Library": library, "Absolute difference": np.abs(manual - library)})
    return matrix, evidence


def run_logistic_comparison(train: pd.DataFrame, test: pd.DataFrame, train_labels: pd.Series,
                            test_labels: pd.Series, freq_counts: dict) -> tuple[list[str], Pipeline, pd.DataFrame]:
    """Report Task 11 and retain its full-training default fit and indexed held-out predictions."""
    weights = training_weight_table(train_labels)
    estimators = {"Default": LogisticRegression(), "Balanced": LogisticRegression(class_weight="balanced")}
    defaults = LogisticRegression().get_params()
    assert estimators["Default"].get_params() == defaults
    assert estimators["Balanced"].get_params() == {**defaults, "class_weight": "balanced"}
    fitted = {name: fit_checkout_logistic(model, train, train_labels, freq_counts)
              for name, model in estimators.items()}
    default_prep = fitted["Default"].named_steps["preprocess"]
    balanced_prep = fitted["Balanced"].named_steps["preprocess"]
    assert default_prep is not balanced_prep
    names = default_prep.get_feature_names_out()
    np.testing.assert_array_equal(names, balanced_prep.get_feature_names_out())
    rows = [
        "## Task 11 — Logistic regression", "",
        f"Both checkout pipelines fitted the same {len(train):,} original training orders. Each uses "
        "the shared feature builder, training restaurant counts, median imputation and numeric scaling, "
        "and mode imputation with first-category-dropped one-hot encoding. Unknown categories are ignored. "
        f"Both fitted preprocessors map {default_prep.n_features_in_} legitimate inputs to the same "
        f"{len(names)} named features. Both scalers recorded the full training count. All fitted "
        "coefficients and intercepts are finite.", "",
        "The default model uses `LogisticRegression()`. The second changes only "
        "`class_weight=\"balanced\"`. Each class receives a per-order weight of training orders divided by "
        "(number of classes × training orders in that class). These weights give each class equal total "
        "weight in the training objective. The training rows are identical for both fits.", "",
        weights.to_markdown(index=False, floatfmt=".8f"), "",
        "The hand-derived weights match scikit-learn and the weighted class totals agree. "
        "Both fits converged without a convergence warning.", "",
        "### Held-out decisions", "",
        f"All figures below describe the same {len(test):,} held-out orders at the fixed 0.5 boundary. "
        "The two probabilities for each order are finite, lie in [0, 1] and sum to one within 1e-12. "
        "An exact tie goes to the first fitted class (0). The reported decisions come from `predict` "
        "and agree with the probability rule for every order.", "",
        "Matrix rows are actual outcomes and columns are decisions. TN counts completed orders left "
        "unflagged, FP counts false alerts, FN counts missed cancellations and TP counts detected cancellations.", "",
    ]
    summary = []
    examples = test_labels.iloc[:5].to_frame("Actual cancelled")
    assert len(examples) == 5
    predictions = {name: predict_checkout_classes(pipeline, test, test_labels) for name, pipeline in fitted.items()}
    for name, decisions in predictions.items():
        matrix, evidence = evaluate_binary(test_labels, decisions["Predicted"])
        tn, fp, fn, tp = matrix.ravel()
        summary.append([name, 0.5, tn, fp, fn, tp, *evidence["Library"]])
        rows.extend([
            f"#### {name} logistic regression", "",
            "| Actual class | Predicted 0 | Predicted 1 |", "| --- | ---: | ---: |",
            f"| 0 (non-cancelled) | {tn} | {fp} |", f"| 1 (cancelled) | {fn} | {tp} |", "",
            evidence.to_markdown(index=False, floatfmt=("", ".12f", ".12f", ".3e")), "",
            f"{name} manual precision, recall and F1 checks: PASS (rtol=0, atol=1e-12).", "",
        ])
        if tp + fp == 0:
            rows.extend([f"The {name.lower()} model flagged zero orders. Its precision is reported as zero.", ""])
        first_five = decisions.iloc[:5].add_prefix(f"{name} ")
        pd.testing.assert_index_equal(first_five.index, examples.index)
        examples = examples.join(first_five, validate="one_to_one")

    comparison = pd.DataFrame(summary, columns=["Model", "Threshold", "TN", "FP", "FN", "TP",
                                                "Precision", "Recall", "F1"]).set_index("Model")
    change = comparison.loc["Balanced"] - comparison.loc["Default"]
    np.testing.assert_array_equal(comparison.loc[["Default", "Balanced"], ["TN", "FP", "FN", "TP"]],
                                  [[2228, 7, 144, 13], [1650, 585, 43, 114]],
                                  err_msg="Task 11 differs from the verified confusion matrices.")
    print("Regenerated Task 11 confusion matrices match the verified checkpoint.")
    rows.extend([
        "### Comparison at the fixed threshold", "",
        comparison.to_markdown(floatfmt=".6f"), "",
        f"Relative to the default fit, the balanced fit changed detected cancellations by {int(change.TP):+d}, "
        f"missed cancellations by {int(change.FN):+d} and false alerts by {int(change.FP):+d}. "
        f"Precision changed by {100 * change.Precision:+.2f} percentage points and recall by "
        f"{100 * change.Recall:+.2f} percentage points.", "",
        "Precision is the share of alerts that are cancellations, TP / (TP + FP). Recall is the share "
        "of cancellations detected, TP / (TP + FN). F1 combines the two as 2TP / (2TP + FP + FN). "
        "A zero denominator gives zero for that metric.", "",
        "### Predictions for the first five test orders", "",
        examples.reset_index().to_markdown(index=False, floatfmt=(".0f", ".0f", ".6f", ".6f", ".0f",
                                                                  ".6f", ".6f", ".0f")), "",
        "`predict_proba` estimates a probability for each class. `predict` makes one class decision. "
        "Weighting can shift the scores and therefore the decisions. Calibration of the weighted "
        "probabilities for live cancellation risk has not been established.", "",
        "The held-out figures serve only for reporting. Task 12 will compare legitimate approaches "
        "by mean average precision in stratified five-fold cross-validation on training orders only. "
        "The leaky Task 10 diagnostic is ineligible.", "",
        "Task 11 checks passed.", "",
    ])
    return rows, fitted["Default"], predictions["Default"]


DEFAULT_LR = "Default logistic"
BALANCED_LR = "Balanced logistic"
SMOTE_LR = "SMOTE logistic"
FOREST = "Balanced random forest"
BOOSTER = "Weighted XGBoost"
CV_APPROACHES = (DEFAULT_LR, BALANCED_LR, SMOTE_LR, FOREST, BOOSTER)
FOREST_SETTINGS = dict(n_estimators=200, max_depth=8, min_samples_leaf=5, class_weight="balanced",
                       random_state=42, n_jobs=2)
BOOSTER_SETTINGS = dict(n_estimators=200, max_depth=3, learning_rate=0.1, objective="binary:logistic",
                        eval_metric="logloss", tree_method="hist", device="cpu", random_state=42, n_jobs=2)
SMOTE_SETTINGS = dict(sampling_strategy="auto", random_state=42, k_neighbors=5)


@dataclass
class CancellationCV:
    """The winner keys the candidate factory. Positions and OOF scores refer to original train order."""
    winner: str
    folds: list[tuple[np.ndarray, np.ndarray]]
    fold_counts: pd.DataFrame
    sampler_audit: pd.DataFrame
    metrics: pd.DataFrame
    ranking: pd.DataFrame
    oof_probabilities: pd.DataFrame


def make_cancel_candidate(approach: str, freq_counts: dict, fit_labels: pd.Series) -> Pipeline:
    """Return an unfitted checkout pipeline using only the labels available for this fit."""
    tree = approach in (FOREST, BOOSTER)
    prefix = make_feature_pipeline(freq_counts, "tree" if tree else "linear")
    first = prefix.steps[0][1]
    assert isinstance(first, FunctionTransformer) and first.func is build_features
    assert first.kw_args == {"freq_counts": freq_counts}
    if approach == FOREST:
        model = RandomForestClassifier(**FOREST_SETTINGS)
    elif approach == BOOSTER:
        balance = summarize_classes(fit_labels)
        model = XGBClassifier(**BOOSTER_SETTINGS, scale_pos_weight=balance.negative / balance.positive)
    elif approach == BALANCED_LR:
        model = LogisticRegression(class_weight="balanced")
    elif approach in (DEFAULT_LR, SMOTE_LR):
        model = LogisticRegression()
    else:
        raise ValueError(f"Unknown cancellation approach: {approach}")
    if approach == SMOTE_LR:
        return ImbalancedPipeline([*prefix.steps, ("smote", SMOTE(**SMOTE_SETTINGS)), ("model", model)])
    prefix.steps.append(("model", model))
    return prefix


def stratified_training_folds(inputs: pd.DataFrame, labels: pd.Series) -> tuple[list, pd.DataFrame]:
    """Materialize positions once and reconcile fold coverage and per-class allocations."""
    pd.testing.assert_index_equal(inputs.index, labels.index)
    assert list(inputs) == INPUTS and labels.index.is_unique
    split = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    folds = list(split.split(inputs, labels))
    assert len(folds) == 5
    positions = np.arange(len(labels))
    records = []
    for number, (fit, valid) in enumerate(folds, start=1):
        # Exact partition equality also rules out repeated or overlapping positions.
        np.testing.assert_array_equal(np.sort(np.concatenate([fit, valid])), positions)
        fitting = summarize_classes(labels.iloc[fit])
        validation = summarize_classes(labels.iloc[valid])
        assert min(fitting.positive, fitting.negative, validation.positive, validation.negative) > 0
        records.append((number, fitting.total, fitting.negative, fitting.positive,
                        validation.total, validation.negative, validation.positive))
    np.testing.assert_array_equal(np.sort(np.concatenate([valid for _, valid in folds])), positions)
    counts = pd.DataFrame(records, columns=["Fold", "Fit rows", "Fit 0", "Fit 1", "Validation rows",
                                            "Validation 0", "Validation 1"]).set_index("Fold")
    for column in ("Validation 0", "Validation 1"):
        assert counts[column].max() - counts[column].min() <= 1, "Unbalanced stratified fold allocations."
    return folds, counts


def smote_fold_evidence(pipeline: ImbalancedPipeline, fit_labels: pd.Series,
                        validation: pd.Series, decisions: pd.DataFrame) -> dict:
    """Inspect the sampler already fitted by the pipeline, without generating any further rows."""
    assert isinstance(pipeline, ImbalancedPipeline)
    assert list(pipeline.named_steps) == ["features", "preprocess", "smote", "model"]
    sampler = pipeline.named_steps["smote"]
    assert isinstance(sampler, SMOTE)
    fit = summarize_classes(fit_labels)
    assert sampler.sampling_strategy_ == {1: fit.negative - fit.positive}
    generated = int(sampler.sampling_strategy_[1])
    neighbours = sampler.nn_k_.n_samples_fit_
    assert neighbours == fit.positive
    pd.testing.assert_index_equal(decisions.index, validation.index)
    return {"Fit 0": fit.negative, "Fit 1": fit.positive, "Neighbour fit rows": neighbours,
            "Requested synthetic 1": generated, "Expected fit 0": fit.negative,
            "Expected fit 1": fit.positive + generated, "Validation rows": len(validation),
            "Validation 1": int(validation.sum()), "Predictions": len(decisions)}


def compare_training_candidates(inputs: pd.DataFrame, labels: pd.Series, freq_counts: dict) -> CancellationCV:
    """Fit each candidate once per shared fold and retain validation predictions by order ID."""
    folds, counts = stratified_training_folds(inputs, labels)
    assert len(freq_counts) == 240 and sum(freq_counts.values()) == len(labels)
    oof = pd.DataFrame(np.nan, index=labels.index, columns=list(CV_APPROACHES))
    records, sampler_rows = [], []
    for number, (fit, valid) in enumerate(folds, start=1):
        x_fit, y_fit = inputs.iloc[fit], labels.iloc[fit]
        x_valid, y_valid = inputs.iloc[valid], labels.iloc[valid]
        pd.testing.assert_index_equal(x_fit.index, y_fit.index)
        original_validation = y_valid.copy()
        for approach in CV_APPROACHES:
            pipeline = make_cancel_candidate(approach, freq_counts, y_fit)
            print(f"Task 12 fold {number}/{len(folds)} — fitting {approach}", flush=True)
            with warnings.catch_warnings():
                warnings.simplefilter("error", ConvergenceWarning)
                # Order-ID alignment was checked above. SMOTE receives matrix features and array labels.
                pipeline.fit(x_fit, y_fit.to_numpy())
            prep = pipeline.named_steps["preprocess"]
            assert list(prep.feature_names_in_) == NUMERIC + CATEGORICAL
            numeric = prep.named_transformers_["numeric"]
            categorical = prep.named_transformers_["categorical"]
            encoder = categorical.named_steps["encode"]
            assert numeric.named_steps["impute"].strategy == "median"
            assert categorical.named_steps["impute"].strategy == "most_frequent" and encoder.handle_unknown == "ignore"
            if approach in (FOREST, BOOSTER):
                assert "scale" not in numeric.named_steps and encoder.drop is None
            else:
                assert numeric.named_steps["scale"].n_samples_seen_ == len(fit) and encoder.drop == "first"
            decisions = predict_checkout_classes(pipeline, x_valid, y_valid)
            pd.testing.assert_series_equal(y_valid, original_validation)
            _, evidence = evaluate_binary(y_valid, decisions["Predicted"])
            scores = decisions["P(1)"]
            oof.loc[scores.index, approach] = scores
            fold_metrics = evidence.set_index("Metric")["Library"].to_dict()
            fold_metrics["AP"] = average_precision_score(y_valid, scores, pos_label=1)
            fold_metrics["ROC-AUC"] = roc_auc_score(y_valid, scores)
            values = np.array(list(fold_metrics.values()))
            assert np.isfinite(values).all() and ((values >= 0) & (values <= 1)).all()
            records.append({"Fold": number, "Approach": approach, **fold_metrics})
            if approach == SMOTE_LR:
                sampler_rows.append({"Fold": number, **smote_fold_evidence(pipeline, y_fit, y_valid, decisions)})
            if approach == BOOSTER:
                ratio = pipeline.named_steps["model"].get_params()["scale_pos_weight"]
                assert ratio == counts.at[number, "Fit 0"] / counts.at[number, "Fit 1"]
                counts.loc[number, "XGB weight"] = ratio

    metrics = pd.DataFrame(records).set_index(["Approach", "Fold"])
    expected = pd.MultiIndex.from_product([CV_APPROACHES, range(1, 6)], names=metrics.index.names)
    pd.testing.assert_index_equal(metrics.sort_index().index, expected.sort_values())
    assert len(metrics) == 25 and np.isfinite(oof.to_numpy()).all()
    sampler_audit = pd.DataFrame(sampler_rows).set_index("Fold")
    pd.testing.assert_index_equal(sampler_audit.index, counts.index)
    grouped = metrics.groupby(level="Approach")
    ranking = grouped.mean().rename(columns=lambda metric: f"Mean {metric}")
    ranking["AP fold SD"] = grouped["AP"].agg(lambda ap: np.std(ap.to_numpy(), ddof=0))
    ranking = ranking[["Mean Precision", "Mean Recall", "Mean F1", "Mean AP", "AP fold SD", "Mean ROC-AUC"]]
    # A stable sort preserves the declared A–E order only when unrounded means are exactly equal.
    ranking = ranking.reindex(list(CV_APPROACHES)).sort_values("Mean AP", ascending=False, kind="stable")
    return CancellationCV(ranking.index[0], folds, counts, sampler_audit, metrics, ranking, oof)


def cancellation_cv_report(result: CancellationCV) -> list[str]:
    """Render the fold audit and assess the top two unrounded AP means against both fold SDs."""
    ranking = result.ranking
    best, second = ranking.iloc[0], ranking.iloc[1]
    gap = abs(best["Mean AP"] - second["Mean AP"])
    near_best, near_second = gap < best["AP fold SD"], gap < second["AP fold SD"]
    interpretation = ("The numerical advantage is small relative to observed fold variation."
                      if near_best or near_second else "The gap reaches or exceeds both observed fold SDs.")
    # The five disjoint validation folds partition the original training set.
    full_ratio = result.fold_counts["Validation 0"].sum() / result.fold_counts["Validation 1"].sum()
    fold_ap = result.metrics["AP"].unstack("Fold").loc[ranking.index]
    configs = {
        DEFAULT_LR: "LogisticRegression()",
        BALANCED_LR: 'LogisticRegression(class_weight="balanced")',
        SMOTE_LR: f"SMOTE {SMOTE_SETTINGS}, then LogisticRegression()",
        FOREST: f"RandomForestClassifier {FOREST_SETTINGS}",
        BOOSTER: f"XGBClassifier {BOOSTER_SETTINGS}, scale_pos_weight = fitting negatives / positives",
    }
    return [
        "## Task 12 — Resampling inside the validation loop", "",
        "All five configurations used the same five shuffled, stratified folds of the original training "
        "partition (seed 42). Each order contributed one validation prediction per approach. The only "
        "full-training feature statistic is the target-independent restaurant frequency dictionary permitted "
        "by the assignment. The shared checkout allowlist and rider workload assumption from Task 10 apply.", "",
        "### Folds and positive-class weights", "",
        result.fold_counts.to_markdown(floatfmt=(".0f", ".0f", ".0f", ".0f", ".0f", ".0f", ".0f", ".8f")), "",
        f"Each XGBoost fit used its own fitting-fold ratio shown above. The full-training reference "
        f"ratio for a subsequent refit is {full_ratio:.8f}. Balanced logistic regression and the forest "
        "learn inverse-frequency weights from each fit's labels.", "",
        "### Prespecified candidates", "",
        "| Approach | Configuration (remaining settings use library defaults) |", "| --- | --- |",
        *[f"| {name} | `{config}` |" for name, config in configs.items()], "",
        "Each fit starts with the shared feature builder. Fold-fitted numeric medians and categorical "
        "modes handle missing values. Logistic fits standardise numeric columns and omit the first one-hot "
        "category. Trees use unscaled numeric features and full one-hot encoding. Both ignore unknown categories. "
        "Forest depth and leaf size bound complexity. The two tree ensembles use two CPU workers and folds "
        "run sequentially. The comparison uses fixed settings throughout.", "",
        "### SMOTE evidence", "",
        "The imbalanced-learn pipeline runs FunctionTransformer → ColumnTransformer → SMOTE → LogisticRegression. "
        "During fit, the sampler operates on the numeric preprocessor output. The fitted neighbour counts "
        "match the original fitting-fold minority counts. The requested additions come from the fitted "
        "`sampling_strategy_`; the expected resampled counts are inferred from that strategy. Validation "
        "retains the original order IDs, labels and number of predictions.", "",
        result.sampler_audit.to_markdown(), "",
        "SMOTE interpolates between nearby minority-class vectors only during training. Fractional one-hot "
        "indicators and combinations of derived features can describe orders that could never occur.", "",
        "### Validation metrics and selection", "",
        "Precision, recall and F1 use each estimator's class decisions. PR-AUC is average precision (AP) "
        "and ROC-AUC uses the same class-1 probabilities. The table reports arithmetic means over folds "
        "and the population SD of the five fold AP values (ddof=0).", "",
        ranking.rename(columns={"Mean AP": "Mean PR-AUC (AP)"}).to_markdown(floatfmt=".8f"), "",
        "Average precision by validation fold", "", fold_ap.to_markdown(floatfmt=".8f"), "",
        f"The selected approach is **{result.winner}** (`{configs[result.winner]}`) with mean AP "
        f"{best['Mean AP']:.10f} and fold SD {best['AP fold SD']:.10f}. The runner-up is "
        f"**{second.name}** with mean AP {second['Mean AP']:.10f} and fold SD {second['AP fold SD']:.10f}.", "",
        f"The absolute gap from the unrounded means is {gap:.10g}. Below the winner's SD: "
        f"{'yes' if near_best else 'no'}. Below the runner-up's SD: {'yes' if near_second else 'no'}. "
        f"{interpretation} Fold variation describes sensitivity to the split and provides no formal "
        "significance test. Selection uses the highest unrounded mean AP, with the declared candidate "
        "order breaking exact ties. Held-out test data played no role in selection.", "",
        "Task 12 checks passed.", "",
    ]


def fit_audit_tree(inputs: pd.DataFrame, labels: pd.Series, counts: dict,
                   max_depth: int | None, min_leaf: int) -> Pipeline:
    """Fit a separate unweighted Gini tree on the original checkout rows and check its structure."""
    pd.testing.assert_index_equal(inputs.index, labels.index)
    assert list(inputs) == INPUTS and inputs.index.is_unique
    pipeline = make_feature_pipeline(counts, "tree")
    first = pipeline.steps[0][1]
    assert isinstance(first, FunctionTransformer) and first.func is build_features
    assert first.kw_args == {"freq_counts": counts}
    model = DecisionTreeClassifier(criterion="gini", max_depth=max_depth,
                                   min_samples_leaf=min_leaf, random_state=42)
    pipeline.steps.append(("model", model))
    pipeline.fit(inputs, labels)

    prep = pipeline.named_steps["preprocess"]
    assert list(prep.feature_names_in_) == NUMERIC + CATEGORICAL
    numeric = prep.named_transformers_["numeric"].named_steps
    categorical = prep.named_transformers_["categorical"].named_steps
    assert list(numeric) == ["impute"] and numeric["impute"].strategy == "median"
    assert categorical["impute"].strategy == "most_frequent"
    assert categorical["encode"].drop is None and categorical["encode"].handle_unknown == "ignore"
    width = len(prep.get_feature_names_out())
    assert width == 35, f"Expected 35 full-training tree features, found {width}."
    assert model.n_features_in_ == width and model.criterion == "gini" and model.class_weight is None
    tree = model.tree_
    assert tree.n_node_samples[0] == len(labels), "The root must contain every training order."
    leaf_sizes = tree.n_node_samples[tree.children_left == tree.children_right]
    assert len(leaf_sizes) == model.get_n_leaves() and leaf_sizes.min() >= min_leaf
    assert max_depth is None or model.get_depth() <= max_depth
    return pipeline


def pruned_path_examples(model: DecisionTreeClassifier, names: list[str]) -> list[str]:
    """Translate the leftmost and rightmost complete paths, chosen without using test outcomes."""
    tree = model.tree_
    examples = []
    for go_left in (True, False):
        node = 0
        conditions = []
        while tree.children_left[node] != tree.children_right[node]:
            family, feature = names[tree.feature[node]].split("__", 1)
            threshold = tree.threshold[node]
            if family == "categorical":
                # A full one-hot indicator can only split between zero and one.
                assert 0 <= threshold < 1
                field = next(col for col in CATEGORICAL if feature.startswith(col + "_"))
                category = feature.removeprefix(field + "_").replace("_", " ")
                relation = "differs from" if go_left else "equals"
                condition = f"{field.replace('_', ' ')} {relation} {category}"
            else:
                relation = "is at most" if go_left else "exceeds"
                condition = f"{feature.replace('_', ' ')} {relation} {threshold:.6f}"
            conditions.append(condition)
            node = tree.children_left[node] if go_left else tree.children_right[node]
        label = model.classes_[np.argmax(tree.value[node, 0])]
        decision = "flags the order for cancellation risk" if label == 1 else "leaves the order unflagged"
        context = "When " + " and ".join(conditions) if conditions else "For every order"
        examples.append(f"- {context}, the tree {decision}. This leaf contains {tree.n_node_samples[node]:,} training orders.")
        if not conditions:
            examples.append("The fitted tree has one leaf, so only one distinct path exists.")
            break
    return examples


def tree_pruning_report(train: pd.DataFrame, test: pd.DataFrame, train_labels: pd.Series,
                        test_labels: pd.Series, counts: dict, cv_winner: str) -> list[str]:
    """Compare two prespecified fits, reconcile their root impurities and export the complete shallow tree."""
    assert list(test) == INPUTS
    # Finish both training-only fits before scoring either on the held-out partition.
    unrestricted = fit_audit_tree(train, train_labels, counts, max_depth=None, min_leaf=1)
    pruned = fit_audit_tree(train, train_labels, counts, max_depth=4, min_leaf=20)
    prep = pruned.named_steps["preprocess"]
    assert prep is not unrestricted.named_steps["preprocess"]
    names = prep.get_feature_names_out().tolist()
    np.testing.assert_array_equal(names, unrestricted.named_steps["preprocess"].get_feature_names_out())
    print(f"Task 13 fitted features for both trees ({len(names)}): {', '.join(names)}")
    balance = summarize_classes(train_labels)
    p0, p1 = balance.negative_rate, balance.positive_rate
    np.testing.assert_allclose(p0 + p1, 1, rtol=0, atol=1e-12)
    manual_gini = 1.0 - (p0 ** 2 + p1 ** 2)
    comparison = [
        "| Tree | Training PR-AUC | Test PR-AUC | Train-test gap | Depth | Leaves | Nodes | Root orders | Features |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    impurities = [
        "| Tree | Class 0 orders | Class 1 orders | p0 | p1 | Manual Gini | Root impurity | Absolute difference | Check |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    scores = {}
    for name, pipeline in (("Unrestricted", unrestricted), ("Pre-pruned", pruned)):
        model = pipeline.named_steps["model"]
        library_gini = model.tree_.impurity[0]
        np.testing.assert_allclose(manual_gini, library_gini, rtol=0, atol=1e-9,
                                   err_msg=f"{name} root Gini differs from the training-label calculation.")
        impurities.append(f"| {name} | {balance.negative:,} | {balance.positive:,} | {p0:.10f} | {p1:.10f} "
                          f"| {manual_gini:.12f} | {library_gini:.12f} | {abs(manual_gini - library_gini):.3e} | PASS |")
        train_prob = predict_checkout_classes(pipeline, train, train_labels)["P(1)"]
        test_prob = predict_checkout_classes(pipeline, test, test_labels)["P(1)"]
        train_ap = average_precision_score(train_labels, train_prob, pos_label=1)
        test_ap = average_precision_score(test_labels, test_prob, pos_label=1)
        assert 0 <= train_ap <= 1 and 0 <= test_ap <= 1
        gap = train_ap - test_ap
        scores[name] = (train_ap, test_ap, gap)
        comparison.append(f"| {name} | {train_ap:.8f} | {test_ap:.8f} | {gap:+.8f} | {model.get_depth()} "
                          f"| {model.get_n_leaves()} | {model.tree_.node_count} | {model.tree_.n_node_samples[0]:,} "
                          f"| {model.n_features_in_} |")

    train_change, test_change, gap_change = np.subtract(scores["Pre-pruned"], scores["Unrestricted"])
    np.testing.assert_allclose([scores["Unrestricted"][:2], scores["Pre-pruned"][:2]],
                               [[1.0, 0.08185397], [0.21565486, 0.22275452]], rtol=0, atol=0.5e-8,
                               err_msg="Task 13 differs from the verified AP checkpoint.")
    print("Both trees match the verified Task 13 training and held-out AP checkpoint.")
    gap_direction = "decreased" if gap_change < 0 else "increased" if gap_change > 0 else "stayed constant"
    shallow, deep = pruned.named_steps["model"], unrestricted.named_steps["model"]
    assert shallow.get_depth() <= 4 and len(names) == shallow.n_features_in_
    rules = export_text(shallow, feature_names=names, max_depth=4, decimals=6, show_weights=True)
    assert rules.count("class:") == shallow.get_n_leaves(), "Expected the text to include every pruned leaf."
    return [
        "## Task 13 — Interpretable tree and pruning", "",
        "Both decision trees use Gini splits, seed 42 and unit observation weights. The unrestricted "
        "fit has no depth limit and permits one order per leaf. The pre-pruned fit limits growth to four "
        "levels of splits and requires at least 20 orders per leaf. Both configurations were fixed before scoring.", "",
        "Each checkout pipeline fitted its own median and mode imputers and full one-hot encoder on training "
        "orders. Numeric features retain their original scale. The Stage 2 availability decisions still apply, "
        "including the conditional rider workload snapshot and historical restaurant preparation-time proxy.", "",
        f"Both models scored all {len(train):,} training and {len(test):,} held-out orders in original order. "
        "PR-AUC uses average precision on the estimated cancellation probabilities. Training AP is in-sample. "
        "Test AP is a held-out reporting figure. The signed gap is training AP minus test AP.", "",
        *comparison, "",
        f"Pre-pruning changed depth from {deep.get_depth()} to {shallow.get_depth()} and leaf count from "
        f"{deep.get_n_leaves()} to {shallow.get_n_leaves()}. The signed gap {gap_direction} "
        f"(change {gap_change:+.8f} AP units). Training AP changed by {train_change:+.8f} and held-out AP "
        f"by {test_change:+.8f}.",
        *(["The smaller gap comes from a fall in training AP while held-out AP did not increase."]
          if gap_change < 0 and train_change < 0 and test_change <= 0 else []), "",
        "### Root-node Gini check", "",
        "Gini impurity measures the mixture of classes at a node. A pure node has impurity zero. "
        "Using all original training labels, the manual value is 1 − (p0² + p1²). The check uses "
        "unrounded values, zero relative tolerance and absolute tolerance 1e-9.", "",
        *impurities, "",
        "### Complete pre-pruned rules", "",
        "Numeric thresholds use each feature's units after imputation. One-hot splits test category "
        "indicators. Leaf weights count training orders of classes 0 and 1 respectively. Thresholds "
        "are rounded only for display. These rules describe fitted decisions and carry no causal interpretation.", "",
        "```text", rules.rstrip(), "```", "",
        "### Example checkout decisions", "",
        *pruned_path_examples(shallow, names), "",
        f"Task 12's training-CV selection remains **{cv_winner}**. The trees serve only this interpretability exercise.", "",
        "Task 13 checks passed.", "",
    ]


@dataclass(frozen=True)
class ThresholdSelection:
    threshold: float
    tied_minima: tuple[float, ...]
    sweep: pd.DataFrame


def evaluate_threshold(labels: pd.Series, scores: pd.Series, threshold: float) -> tuple[dict, pd.Series]:
    """Score one fixed operating point and reconcile integer business cost order by order."""
    pd.testing.assert_index_equal(labels.index, scores.index)
    flags = pd.Series(cancellation_flags(scores, threshold).astype(int), index=scores.index)
    matrix, metrics = evaluate_binary(labels, flags)
    tn, fp, fn, tp = map(int, matrix.ravel())
    total = FN_COST_INR * fn + FP_COST_INR * fp
    per_order = FN_COST_INR * (labels.eq(1) & flags.eq(0)) + FP_COST_INR * (labels.eq(0) & flags.eq(1))
    assert total == int(per_order.sum()) and int(flags.sum()) == tp + fp
    normalized = total * 1000.0 / len(labels)
    assert np.isfinite(normalized) and normalized >= 0
    assert metrics["Library"].between(0, 1).all()
    return {"Threshold": threshold, "TN": tn, "FP": fp, "FN": fn, "TP": tp, "Flagged": tp + fp,
            **metrics.set_index("Metric")["Library"].to_dict(),
            "Total cost INR": total, "INR per 1,000": normalized}, flags


def select_cost_threshold(train_labels: pd.Series, oof_scores: pd.Series) -> ThresholdSelection:
    """Choose solely from the aligned training OOF scores, comparing exact integer costs."""
    pd.testing.assert_index_equal(train_labels.index, oof_scores.index)
    assert train_labels.index.is_unique and len(train_labels) == 9568
    grid = np.arange(5, 96) / 100.0
    assert len(np.unique(grid)) == len(grid) == 91 and grid[0] == 0.05 and grid[-1] == 0.95
    assert np.count_nonzero(grid == 0.5) == 1 and (np.diff(grid) > 0).all()
    np.testing.assert_allclose(np.diff(grid), 0.01, rtol=0, atol=1e-15)
    records = [evaluate_threshold(train_labels, oof_scores, float(t))[0] for t in grid]
    sweep = pd.DataFrame(records).set_index("Threshold")
    np.testing.assert_array_equal(sweep.index, grid)
    assert np.isfinite(sweep.to_numpy()).all()
    assert (sweep[["Flagged", "TP", "FP"]].diff().iloc[1:] <= 0).all().all()
    assert (sweep[["FN", "TN"]].diff().iloc[1:] >= 0).all().all()
    costs = sweep["Total cost INR"]
    minima = tuple(float(t) for t in costs.index[costs == costs.min()])
    chosen = max(minima)
    assert costs.at[chosen] == costs.min() and chosen == minima[-1]
    return ThresholdSelection(chosen, minima, sweep)


def save_threshold(payload: dict, scores: pd.Series, flags: pd.Series) -> None:
    """Validate the serialized training contract and held-out flag equality before atomic publication."""
    pd.testing.assert_index_equal(scores.index, flags.index)
    if THRESHOLD_PATH.is_file():
        checkpoint = json.loads(THRESHOLD_PATH.read_text(encoding="utf-8"))
        assert checkpoint == payload, "Regenerated threshold contract differs from the existing artefact."
        np.testing.assert_array_equal(cancellation_flags(scores, checkpoint["threshold"]), flags.to_numpy())
        return
    THRESHOLD_PATH.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=THRESHOLD_PATH.parent) as directory:
        staged = Path(directory) / THRESHOLD_PATH.name
        # json.dumps emits LF. Translate it once, including the final newline.
        staged.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n",
                          encoding="utf-8", newline="\r\n")
        loaded = json.loads(staged.read_text(encoding="utf-8"))
        assert loaded == payload and type(loaded["threshold"]) is float
        np.testing.assert_array_equal(cancellation_flags(scores, loaded["threshold"]), flags.to_numpy())
        staged.replace(THRESHOLD_PATH)
    assert json.loads(THRESHOLD_PATH.read_text(encoding="utf-8")) == loaded


def cost_table(frame: pd.DataFrame) -> str:
    """Render thresholds, integer counts and display-rounded rates without changing the sweep."""
    formats = {"Threshold": ".2f", "Precision": ".6f", "Recall": ".6f", "F1": ".6f", "INR per 1,000": ".2f"}
    return frame.to_markdown(index=False, floatfmt=tuple(formats.get(col, ".0f") for col in frame))


@dataclass
class ThresholdEvidence:
    """Original Task 14 results against which the reloaded pipeline is checked."""
    contract: dict
    flags: pd.Series
    metrics: dict
    average_precision: float


def threshold_report(selection: ThresholdSelection, winner: str, digest: str, train_labels: pd.Series,
                     oof_scores: pd.Series, test_labels: pd.Series,
                     predictions: pd.DataFrame) -> tuple[list[str], ThresholdEvidence]:
    """Apply the already frozen training threshold to the exact Task 11 held-out scores."""
    threshold, sweep = selection.threshold, selection.sweep
    scores = predictions["P(1)"]
    selected, selected_flags = evaluate_threshold(test_labels, scores, threshold)
    baseline, baseline_flags = evaluate_threshold(test_labels, scores, 0.5)
    # Only exact ties may change the verified Task 11 default decisions from 0 to 1.
    ties = scores.eq(0.5)
    old = predictions["Predicted"]
    expected_changes = ties.astype(int)
    np.testing.assert_array_equal(baseline_flags - old, expected_changes)
    original = confusion_matrix(test_labels, old, labels=[0, 1])
    tied_neg = int((ties & test_labels.eq(0)).sum())
    tied_pos = int((ties & test_labels.eq(1)).sum())
    change_at_half = np.array([[-tied_neg, tied_neg], [-tied_pos, tied_pos]])
    np.testing.assert_array_equal(confusion_matrix(test_labels, baseline_flags, labels=[0, 1]),
                                  original + change_at_half)
    test_ap = average_precision_score(test_labels, scores, pos_label=1)
    pooled_ap = average_precision_score(train_labels, oof_scores, pos_label=1)
    assert 0 <= test_ap <= 1 and 0 <= pooled_ap <= 1
    assert threshold == 0.13 and sweep.at[threshold, "Total cost INR"] == 54510
    np.testing.assert_array_equal([selected[key] for key in ("TN", "FP", "FN", "TP")], [2003, 232, 76, 81])
    np.testing.assert_allclose(test_ap, 0.33446011, rtol=0, atol=0.5e-8)

    oof_comparison = sweep.loc[[threshold, 0.5]].reset_index()
    oof_comparison.insert(0, "Rule", ["Selected", "Fixed"])
    test_comparison = pd.DataFrame([{"Rule": "Selected", **selected}, {"Rule": "Fixed", **baseline}])
    oof_change = sweep.at[threshold, "INR per 1,000"] - sweep.at[0.5, "INR per 1,000"]
    delta = selected["INR per 1,000"] - baseline["INR per 1,000"]
    direction = "decrease" if delta < 0 else "increase" if delta > 0 else "change"
    if baseline["Total cost INR"]:
        relative = f"{100 * abs(delta) / baseline['INR per 1,000']:.2f}% {direction}"
    else:
        relative = f"{direction} from zero baseline cost, so percentage change is undefined"

    payload = {
        "threshold": threshold, "model": winner, "positive_class": 1, "decision_rule": DECISION_RULE,
        "selection_source": "training out-of-fold predictions", "cv_folds": 5, "cv_seed": 42,
        "false_negative_cost_inr": FN_COST_INR, "false_positive_cost_inr": FP_COST_INR,
        "cost_per_orders": 1000, "training_orders": len(train_labels), "training_sha256": digest,
        "threshold_grid": {"start": 0.05, "end": 0.95, "step": 0.01},
        "tie_break": "highest threshold at minimum total integer cost",
        "oof_cost_inr_per_1000": float(sweep.at[threshold, "INR per 1,000"]),
    }
    save_threshold(payload, scores, selected_flags)
    tie_list = ", ".join(f"{t:.2f}" for t in selection.tied_minima)
    rows = [
        "## Task 14 — Threshold tuning by business cost", "",
        f"For **{winner}**, each of the {len(oof_scores):,} training orders has one class-1 score from "
        "the Task 12 fit that excluded its validation fold. The sweep reuses these five folds (seed 42). "
        f"Pooled OOF AP is {pooled_ap:.8f}, computed across all training scores. Task 12 ranked models "
        "by the arithmetic mean of the five fold AP values.", "",
        "An order is flagged when its unrounded class-1 probability equals or exceeds the threshold. "
        f"A missed cancellation costs INR {FN_COST_INR} and an unnecessary confirmation costs INR {FP_COST_INR}. "
        "Cost per 1,000 orders equals (120 × FN + 15 × FP) × 1,000 / partition size. "
        "Costs calculated from confusion-matrix cells reconcile with the sum of individual order costs.", "",
        "### Training out-of-fold sweep", "", cost_table(sweep.reset_index()), "",
        f"The minimum total OOF cost was INR {int(sweep.at[threshold, 'Total cost INR']):,}. "
        f"Thresholds attaining it: {tie_list}. The selected threshold is **{threshold:.2f}**. "
        "The implementation breaks exact integer-cost ties by taking the highest threshold, "
        "which gives the smallest or equal flagged workload among the tied rules.", "",
        cost_table(oof_comparison), "",
        f"OOF cost changed by INR {oof_change:+,.2f} per 1,000 orders from the fixed 0.50 comparison. "
        "The threshold was frozen before the held-out comparison. Held-out data played no role in selection.", "",
        "### Held-out comparison", "",
        f"Both rules use the same {len(scores):,} indexed Task 11 probabilities from the selected model "
        f"fitted on all {len(train_labels):,} training orders.", "", cost_table(test_comparison), "",
    ]
    for rule, record in (("Selected", selected), ("Fixed", baseline)):
        rows.extend([f"**{rule} rule at {record['Threshold']:.2f}**", "",
                     "| Actual class | Predicted 0 | Predicted 1 |", "| --- | ---: | ---: |",
                     f"| 0 (non-cancelled) | {record['TN']} | {record['FP']} |",
                     f"| 1 (cancelled) | {record['FN']} | {record['TP']} |", ""])
    rows.extend([
        f"Task 11 assigns an exact 0.50 tie to class 0. Task 14 flags it. There were {int(ties.sum())} "
        f"such held-out orders, accounting for {tied_neg} additional false alerts and {tied_pos} "
        "additional detected cancellations relative to Task 11’s verified confusion matrix.", "",
        f"Using the selected rule changed the number of flagged orders by {selected['Flagged'] - baseline['Flagged']:+d}, "
        f"detected cancellations by {selected['TP'] - baseline['TP']:+d}, misses by {selected['FN'] - baseline['FN']:+d} "
        f"and false alerts by {selected['FP'] - baseline['FP']:+d}. Precision changed by "
        f"{100 * (selected['Precision'] - baseline['Precision']):+.2f} percentage points and recall by "
        f"{100 * (selected['Recall'] - baseline['Recall']):+.2f} percentage points. The absolute cost difference "
        f"was INR {abs(delta):,.2f} per 1,000 orders ({relative}).", "",
        f"Held-out AP was {test_ap:.8f}. Both rules rank orders using the same scores, so changing "
        "the decision threshold leaves AP unchanged.", "",
        "The assignment prices only false negatives and false positives on synthetic orders. Live dispatch, "
        "staffing and contact costs may differ. Reusing CV evidence for model and threshold selection "
        "can make the minimum observed OOF cost optimistic.", "",
        f"The numeric threshold, inclusive rule, costs and training provenance were saved in "
        f"`{THRESHOLD_PATH.as_posix()}`. Reload verification passed and reproduced every held-out flag.", "",
        "Task 14 checks passed.", "",
    ])
    return rows, ThresholdEvidence(payload, selected_flags, selected, test_ap)


def verify_final_pipeline(pipeline: Pipeline, winner: str, freq_counts: dict) -> np.ndarray:
    """Verify the fitted checkout contract, then return feature names in estimator input order."""
    assert isinstance(pipeline, Pipeline) and list(pipeline.named_steps) == ["features", "preprocess", "model"]
    features, prep, model = (step for _, step in pipeline.steps)
    assert isinstance(features, FunctionTransformer) and features.func is build_features
    assert features.kw_args == {"freq_counts": freq_counts}, "Stored frequencies differ from original training counts."
    assert len(freq_counts) == 240 and sum(freq_counts.values()) == 9568
    assert isinstance(prep, ColumnTransformer) and prep.remainder == "drop"
    check_is_fitted(prep)
    assert list(prep.feature_names_in_) == NUMERIC + CATEGORICAL and prep.n_features_in_ == 19
    selectors = {name: cols for name, _, cols in prep.transformers}
    assert selectors == {"numeric": NUMERIC, "categorical": CATEGORICAL}, "Unexpected estimator inputs."
    excluded = {"order_id", "customer_id", "restaurant_id", "order_ts", "prep_time_min",
                "delivery_time_min", "cancelled", "refund_issued", "is_value_outlier"}
    assert excluded.isdisjoint(prep.feature_names_in_)
    numeric = prep.named_transformers_["numeric"].named_steps
    categorical = prep.named_transformers_["categorical"].named_steps
    assert list(numeric) == ["impute", "scale"] and list(categorical) == ["impute", "encode"]
    assert isinstance(numeric["impute"], SimpleImputer) and numeric["impute"].strategy == "median"
    assert isinstance(numeric["scale"], StandardScaler) and numeric["scale"].n_samples_seen_ == sum(freq_counts.values())
    assert isinstance(categorical["impute"], SimpleImputer) and categorical["impute"].strategy == "most_frequent"
    encoder = categorical["encode"]
    assert isinstance(encoder, OneHotEncoder) and encoder.drop == "first" and encoder.handle_unknown == "ignore"
    names = prep.get_feature_names_out()
    assert winner == DEFAULT_LR and type(model) is LogisticRegression, "Expected the Task 12 default logistic winner."
    check_is_fitted(model)
    assert model.get_params() == LogisticRegression().get_params(), "Classifier settings differ from the winning recipe."
    np.testing.assert_array_equal(model.classes_, [0, 1])
    assert len(set(names)) == len(names) == model.n_features_in_ == 30
    assert model.coef_.shape == (1, len(names)) and model.intercept_.shape == (1,)
    assert np.isfinite(model.coef_).all() and np.isfinite(model.intercept_).all()
    return names


def check_reloaded_orders(pipeline: Pipeline, checkout: pd.DataFrame, labels: pd.Series,
                          original: pd.DataFrame, original_flags: pd.Series,
                          cutoff: float) -> tuple[pd.Series, np.ndarray, np.ndarray]:
    """Compare both class probabilities and the inclusive business flags in original order."""
    pd.testing.assert_index_equal(checkout.index, original.index)
    pd.testing.assert_index_equal(checkout.index, original_flags.index)
    actual = predict_checkout_classes(pipeline, checkout, labels)
    columns = ["P(0)", "P(1)"]  # predict_checkout_classes maps model.classes_ to these columns.
    expected = original[columns].to_numpy()
    measured = actual[columns].to_numpy()
    np.testing.assert_allclose(measured, expected, rtol=0, atol=1e-9,
                               err_msg="Reload changed cancellation probabilities.")
    flags = cancellation_flags(actual["P(1)"], cutoff)
    np.testing.assert_array_equal(flags, original_flags.to_numpy(), err_msg="Reload changed business flags.")
    return actual["P(1)"], flags, np.abs(measured - expected)


def publish_cancel_pipeline(pipeline: Pipeline, winner: str, freq_counts: dict, checkout: pd.DataFrame,
                            labels: pd.Series, original: pd.DataFrame, evidence: ThresholdEvidence) -> list[str]:
    """Publish the exact Task 11 fit only after a verified round trip on the held-out orders."""
    names = verify_final_pipeline(pipeline, winner, freq_counts)
    contract = json.loads(THRESHOLD_PATH.read_text(encoding="utf-8"))
    # Compare every key, value and JSON type to the contract regenerated from the training OOF sweep.
    assert json.dumps(contract, sort_keys=True, allow_nan=False) == json.dumps(
        evidence.contract, sort_keys=True, allow_nan=False), "Threshold contract differs from Task 14."
    assert contract["model"] == winner and contract["decision_rule"] == DECISION_RULE and contract["positive_class"] == 1
    cutoff = contract["threshold"]
    assert type(cutoff) is float and cancellation_flags([cutoff], cutoff).item(), "Equality must flag an order."
    assert list(checkout) == INPUTS and checkout.index.is_unique and len(checkout) == 2392
    pd.testing.assert_index_equal(checkout.index, labels.index)
    first = checkout.iloc[:5]
    assert len(first) == 5

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=MODEL_PATH.parent) as directory:
        staged = Path(directory) / MODEL_PATH.name
        joblib.dump(pipeline, staged, compress=3)
        size = staged.stat().st_size
        assert 0 < size < 25_000_000, f"Cancellation pipeline size {size:,} bytes is outside the permitted range."
        staged_digest = hashlib.sha256(staged.read_bytes()).hexdigest()
        restored = joblib.load(staged)  # Only the file just produced by this run is trusted.
        np.testing.assert_array_equal(verify_final_pipeline(restored, winner, freq_counts), names)
        # Stage 3 can reuse this fitted prefix directly, including its column order.
        before = pipeline[:-1].transform(first)
        after = restored[:-1].transform(first)
        before = before.toarray() if issparse(before) else before
        after = after.toarray() if issparse(after) else after
        assert after.shape == (5, len(names)) and np.isfinite(after).all()
        np.testing.assert_array_equal(after, before)
        sample_scores, sample_flags, sample_diff = check_reloaded_orders(
            restored, first, labels.iloc[:5], original.iloc[:5], evidence.flags.iloc[:5], cutoff)
        all_scores, _, all_diff = check_reloaded_orders(restored, checkout, labels, original, evidence.flags, cutoff)
        metrics, _ = evaluate_threshold(labels, all_scores, cutoff)
        assert metrics == evidence.metrics, "Reloaded decisions no longer reproduce Task 14 metrics and cost."
        ap = average_precision_score(labels, all_scores, pos_label=1)
        np.testing.assert_allclose(ap, evidence.average_precision, rtol=0, atol=1e-12)
        staged.replace(MODEL_PATH)

    digest = hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest()
    assert digest == staged_digest and MODEL_PATH.stat().st_size == size
    table = pd.DataFrame({
        "Order ID": first.index, "Original P(cancelled=1)": original["P(1)"].iloc[:5].to_numpy(),
        "Reloaded P(cancelled=1)": sample_scores.to_numpy(), "Absolute difference": np.abs(
            sample_scores.to_numpy() - original["P(1)"].iloc[:5].to_numpy()),
        "Original threshold flag": evidence.flags.iloc[:5].to_numpy(), "Reloaded threshold flag": sample_flags.astype(int),
    })
    prevalence = labels.eq(1).mean()
    model = restored.named_steps["model"]
    return [
        "## Task 16 — Final model artefact", "",
        f"**{winner}** won by highest unrounded mean training-fold average precision. The complete fitted "
        f"`{type(model).__name__}` pipeline from Tasks 11 and 14 was saved with joblib compression level 3. "
        f"Estimator settings: `{json.dumps(model.get_params(), sort_keys=True)}`.", "",
        f"`{MODEL_PATH.as_posix()}` contains {size:,} bytes ({size / 1_000_000:.6f} decimal MB). "
        "Strictly under 25,000,000 bytes: PASS.", "",
        f"SHA-256 of the published bytes: `{digest}`. This fingerprint identifies this file. "
        "A different software environment can produce different serialized bytes.", "",
        f"The fitted steps are `{' → '.join(restored.named_steps)}`. The feature transformer retains "
        f"frequencies for {len(freq_counts):,} restaurants from {sum(freq_counts.values()):,} original training orders. "
        f"The linear preprocessor maps {restored.named_steps['preprocess'].n_features_in_} engineered columns "
        f"to {len(names)} transformed features. Fitted class order is `{model.classes_.tolist()}`, with 1 meaning cancelled.", "",
        "### Reload verification", "",
        table.to_markdown(index=False, floatfmt=(".0f", ".12f", ".12f", ".3e", ".0f", ".0f")), "",
        f"Maximum absolute difference across both probability columns: {sample_diff.max():.10g} for the first five "
        f"orders and {all_diff.max():.10g} for all {len(labels):,} held-out orders (rtol=0, atol=1e-9). "
        f"All threshold flags matched Task 14 exactly, including the five-order check. The shared rule "
        "also flagged a probability exactly equal to the cutoff.", "",
        f"At the loaded threshold {cutoff:.2f}, the reloaded model reproduced TN {metrics['TN']}, FP {metrics['FP']}, "
        f"FN {metrics['FN']} and TP {metrics['TP']}. Cost was INR {metrics['Total cost INR']:,} in total "
        f"and INR {metrics['INR per 1,000']:,.2f} per 1,000 orders. Held-out AP was {ap:.8f}, "
        f"{ap / prevalence:.3f} times the no-skill prevalence of {prevalence:.8f}. This comparison supplies "
        "the AP reference for the later release gate.", "",
        "### Inference and fitted preprocessing", "",
        f"Load the trusted pipeline and `{THRESHOLD_PATH.as_posix()}`. Supply the raw checkout fields "
        f"`{', '.join(INPUTS)}`. Identify class 1 in `classes_`, take its `predict_proba` column and apply "
        "`src.thresholds.cancellation_flags` with the JSON threshold. The production flag includes equality. "
        "The classifier’s `predict` method uses its default boundary.", "",
        "Inference requires the importable `src/features.py` and its repository-relative "
        "`data/restaurants.csv` lookup. Use the embedded training counts for every request. The pipeline "
        "constructs features, imputes, scales and encodes them. The rider workload assumption from Task 10 "
        "applies. Calibration for live orders has not been independently validated.", "",
        f"The neural challenger can reuse `pipeline[:-1].transform(checkout_rows)`. The first five orders "
        f"produced the same 5 × {len(names)} matrix in fitted feature order before and after reload.", "",
        "**Never load a model artefact from an untrusted source.** Joblib uses pickle-based serialization "
        "and can execute code while loading.", "",
        "Task 16 checks passed. Part B Stage 2 verification is complete.", "",
    ]


def main() -> None:
    """Reproduce cancellation Tasks 9–16 and publish the verified final model."""
    with TRAIN_PATH.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    assert digest == TRAIN_SHA256, f"Training SHA-256 mismatch. Expected {TRAIN_SHA256}, found {digest}."
    train, test = read_labels(TRAIN_PATH), read_labels(TEST_PATH)
    assert train.index.intersection(test.index).empty, "Training and test order IDs overlap."
    training = summarize_classes(train)
    held_out = summarize_classes(test)
    # These Part A counts are comparison evidence only. The report uses the measured counts.
    for name, balance, checkpoint in [("Training", training, (9568, 626)), ("Test", held_out, (2392, 157))]:
        observed = (balance.total, balance.positive)
        assert observed == checkpoint, f"{name} (orders, cancellations): expected {checkpoint}, found {observed}."

    accuracy = dummy_accuracy(train, test, held_out)
    train_ap = constant_score_ap(train, training.positive_rate, training)
    test_ap = constant_score_ap(test, training.positive_rate, held_out)
    np.testing.assert_allclose([accuracy, train_ap, test_ap], [0.934365, 0.065426, 0.065635],
                               rtol=0, atol=0.5e-6, err_msg="Task 9 baseline checkpoint differs.")
    print("Regenerated Task 9 baselines match the verified figures at their published precision.")

    rows = [
        "# Part B Stage 2 — Cancellation-risk classification", "",
        "## Task 9 — Framing and imbalance diagnostics", "",
        "At checkout, the operations team needs to decide which orders warrant a proactive confirmation call. "
        "This supervised binary classification problem uses the observed outcome `cancelled`. "
        "The positive class (1) is a cancelled order and the negative class (0) is a non-cancelled order. "
        "The quantity of interest is `P(cancelled = 1 | order-time features)`.", "",
        "For these synthetic orders, the assignment assigns INR 120 to a missed cancellation "
        "(false negative, wasted rider dispatch) and INR 15 to a flag on a non-cancelled order "
        "(false positive, a confirmation call).", "",
        "### Class balance on the original Part A split", "",
        "Part A allocated 80% of orders to training and 20% to testing, stratified by cancellation "
        "with seed 42. Task 9 uses the original unimputed partitions in file order. "
        "Held-out labels are used only to describe the split and report the fixed baselines.", "",
        "| Dataset | Total orders | Non-cancelled orders | Cancelled orders | Non-cancelled proportion | Cancellation proportion |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, balance in [("Training", training), ("Test", held_out)]:
        rows.append(f"| {name} | {balance.total:,} | {balance.negative:,} | {balance.positive:,} "
                    f"| {balance.negative_rate:.4%} | {balance.positive_rate:.4%} |")
    rows.extend([
        "", "Cancellation is rare in both partitions. Stratification preserved similar positive proportions.", "",
        f"The training-file SHA-256 `{digest}` matches the Part A checkpoint. Both partitions contain "
        "exactly labels 0 and 1 with no missing targets. Order IDs are present, unique within each "
        "partition and disjoint across partitions. The measured sizes and cancellation counts match "
        "the checkpoint. Counts cover every order and the two class proportions sum to one in each partition.", "",
        "### Reporting baselines", "",
        "The never-cancelled dummy was fitted on training labels alone, with one placeholder zero per "
        f"order as input. Every held-out prediction was zero. Test accuracy was **{accuracy:.4%}**. "
        f"The independent count check gives {held_out.negative:,} / {held_out.total:,} "
        f"= {held_out.negative_rate:.4%}, agreeing within an absolute tolerance of 1e-12.", "",
        "The primary evaluation metric is precision–recall AUC, computed throughout Stage 2 as "
        "average precision (AP) with `sklearn.metrics.average_precision_score`. AP weights precision "
        "by the increase in recall as the score threshold falls. Trapezoidal integration can give a different value.", "",
        f"Every order received the same score, the training cancellation prevalence ({training.positive_rate:.6f}). "
        f"Training no-skill AP was {train_ap:.6f}. The primary held-out no-skill AP reference was **{test_ap:.6f}**. "
        "With all scores tied, all orders enter together. Each AP equals the positive proportion of "
        "its own partition within an absolute tolerance of 1e-12.", "",
        "### Why precision–recall AUC is the headline metric", "",
        f"The never-cancelled dummy achieves {accuracy:.4%} test accuracy while identifying zero "
        "cancellations, so accuracy alone rewards predicting the common outcome. "
        "ROC-AUC measures ranking quality but does not directly reveal the precision of rare cancellation "
        "alerts, while PR-AUC summarizes alert precision across levels of recall for cancelled orders.", "",
        "Task 9 checks passed.", "",
    ])
    train_orders = read_audit_orders(TRAIN_PATH, train)
    test_orders = read_audit_orders(TEST_PATH, test)
    freq_counts = train_orders["restaurant_id"].value_counts().to_dict()
    rows.extend(run_leakage_audit(train_orders, test_orders, train, test, freq_counts))
    logistic_rows, default_fit, default_predictions = run_logistic_comparison(
        checkout_inputs(train_orders), checkout_inputs(test_orders), train, test, freq_counts)
    rows.extend(logistic_rows)
    cv_result = compare_training_candidates(checkout_inputs(train_orders), train, freq_counts)
    rows.extend(cancellation_cv_report(cv_result))
    # Compare regenerated means with the verified Task 12 checkpoint at its published precision.
    assert cv_result.winner == DEFAULT_LR and cv_result.ranking.index[1] == SMOTE_LR
    np.testing.assert_allclose(cv_result.ranking.loc[list(CV_APPROACHES), "Mean AP"],
                               [0.26417655, 0.25247827, 0.25278391, 0.24415806, 0.25195348],
                               rtol=0, atol=0.5e-8, err_msg="Task 12 mean AP checkpoint differs.")
    print("Regenerated Task 12 winner, runner-up and five mean AP values match the verified checkpoint.")
    rows.extend(tree_pruning_report(checkout_inputs(train_orders), checkout_inputs(test_orders),
                                    train, test, freq_counts, cv_result.winner))
    # Task 11 already fitted and scored this exact winning recipe on the original split.
    recipe = make_cancel_candidate(cv_result.winner, freq_counts, train)
    assert type(default_fit.named_steps["model"]) is type(recipe.named_steps["model"])
    assert default_fit.named_steps["model"].get_params() == recipe.named_steps["model"].get_params()
    oof_scores = cv_result.oof_probabilities[cv_result.winner]
    selection = select_cost_threshold(train, oof_scores)
    threshold_rows, threshold_evidence = threshold_report(
        selection, cv_result.winner, digest, train, oof_scores, test, default_predictions)
    rows.extend(threshold_rows)
    # The explanation booster uses the frozen Task 12 recipe. The logistic fit and threshold stay separate.
    train_inputs, test_inputs = checkout_inputs(train_orders), checkout_inputs(test_orders)
    pd.testing.assert_index_equal(train_inputs.index, train.index)
    pd.testing.assert_index_equal(test_inputs.index, test.index)
    booster_pipeline = make_cancel_candidate(BOOSTER, freq_counts, train)
    ratio = training.negative / training.positive
    settings = {**BOOSTER_SETTINGS, "scale_pos_weight": ratio}
    params = booster_pipeline.named_steps["model"].get_params()
    assert all(params[key] == value for key, value in settings.items()) and params["early_stopping_rounds"] is None
    booster_pipeline.fit(train_inputs, train)
    rows.extend(explain_cancel_booster(booster_pipeline, train_inputs, test_inputs, settings,
                                       cv_result.winner, selection.threshold))
    rows[rows.index("Task 15 checks passed. Task 16 remains pending.")] = "Task 15 checks passed."
    rows.extend(publish_cancel_pipeline(default_fit, cv_result.winner, freq_counts, test_inputs,
                                        test, default_predictions, threshold_evidence))
    report = "\n".join(rows)
    REPORT_PATH.write_text(report, encoding="utf-8")
    print(report)
    print(f"Generated {REPORT_PATH.as_posix()}.")


if __name__ == "__main__":
    main()
