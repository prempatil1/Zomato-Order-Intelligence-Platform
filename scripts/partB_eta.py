"""Run Part B Stage 1 from the repository root with python -m scripts.partB_eta."""

from pathlib import Path

import numpy as np
import pandas as pd


TARGET = "delivery_time_min"
REPORT_PATH = Path("reports/partB_eta_model.md")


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


def main() -> None:
    """Fit the mean baseline, score the fixed test split and write Task 1."""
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
    REPORT_PATH.write_text("\n".join(report), encoding="utf-8")


if __name__ == "__main__":
    main()
