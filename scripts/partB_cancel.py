"""Run cancellation-risk Task 9 from the repository root with python -m scripts.partB_cancel."""

from dataclasses import dataclass
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, average_precision_score


TRAIN_PATH = Path("data/train.csv")
TEST_PATH = Path("data/test.csv")
REPORT_PATH = Path("reports/partB_cancel_risk.md")
TRAIN_SHA256 = "6562cc15e32b27fb224cf0a0f5969257d14c6c5bbd044721afbdfeaa6167a411"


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


def main() -> None:
    """Check the Part A split and publish measured Task 9 evidence after all checks pass."""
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
        "Task 9 checks passed. Tasks 10–16 remain pending.", "",
    ])
    report = "\n".join(rows)
    REPORT_PATH.write_text(report, encoding="utf-8")
    print(report)
    print(f"Generated {REPORT_PATH.as_posix()}.")


if __name__ == "__main__":
    main()
