"""Run cancellation-risk Tasks 9–11 from the repository root with python -m scripts.partB_cancel."""

from dataclasses import dataclass
import hashlib
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix, f1_score, precision_score,
    recall_score, roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.utils.class_weight import compute_class_weight

from src.features import CATEGORICAL, INPUTS, NUMERIC, build_features, make_feature_pipeline


TRAIN_PATH = Path("data/train.csv")
TEST_PATH = Path("data/test.csv")
REPORT_PATH = Path("reports/partB_cancel_risk.md")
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
    np.testing.assert_allclose(probabilities.sum(axis=1), 1, rtol=0, atol=1e-12)
    # Class-labelled columns explicitly map predict_proba's order to cancellation labels.
    by_class = pd.DataFrame(probabilities, index=inputs.index, columns=classes)
    # Binary logistic regression breaks an exact tie in favour of classes_[0].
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
                            test_labels: pd.Series, freq_counts: dict) -> list[str]:
    """Evaluate the two prespecified checkout models and build the Task 11 report section."""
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
    for name, pipeline in fitted.items():
        decisions = predict_checkout_classes(pipeline, test, test_labels)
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
        "Task 11 checks passed. Tasks 12–16 remain pending.", "",
    ])
    return rows


def main() -> None:
    """Regenerate the split checks, baselines, leakage diagnostic and checkout logistic results."""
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
    rows.extend(run_logistic_comparison(checkout_inputs(train_orders), checkout_inputs(test_orders),
                                        train, test, freq_counts))
    report = "\n".join(rows)
    REPORT_PATH.write_text(report, encoding="utf-8")
    print(report)
    print(f"Generated {REPORT_PATH.as_posix()}.")


if __name__ == "__main__":
    main()
