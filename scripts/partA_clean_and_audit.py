"""Run Part A Tasks 2–8 and write reproducible audit reports.

Run from the repository root with:
    python -m scripts.partA_clean_and_audit
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.analysis import (
    EDAResults,
    PartAAnalysisResults,
    run_training_analysis,
    run_training_eda,
)
from src.cleaning import (
    clean_orders,
    flag_outliers,
    impute_train_test,
    validate_clean_orders,
)
from src.statistical_tests import (
    StatisticalTestResults,
    run_training_statistical_tests,
    write_statistical_report,
)


REFERENCE_COUNTS = {
    "Before cleaning": {"row_count": 12_400, "missing_cells": 1_245},
    "After step 1: remove exact duplicates": {"row_count": 12_000, "missing_cells": 1_200},
    "After step 2: standardise strings": {"row_count": 12_000, "missing_cells": 1_440},
    "After step 3: correct types": {"row_count": 12_000, "missing_cells": 1_440},
    "After step 4: remove impossible values": {"row_count": 11_960, "missing_cells": 1_437},
}
REPORT_PATH = Path("reports/partA_data_audit.md")
STATISTICAL_REPORT_PATH = Path("reports/partA_statistical_tests.md")
TRAIN_PATH = Path("data/train.csv")
TEST_PATH = Path("data/test.csv")
TRAIN_IMPUTED_PATH = Path("data/train_imputed.csv")
TEST_IMPUTED_PATH = Path("data/test_imputed.csv")


def build_reference_comparison(audit: pd.DataFrame) -> pd.DataFrame:
    """Compare actual audit records with references without replacing actual data."""

    comparison = audit.copy()
    comparison["official_reference_rows"] = comparison["stage"].map(
        lambda stage: REFERENCE_COUNTS[stage]["row_count"]
    )
    comparison["official_reference_missing_cells"] = comparison["stage"].map(
        lambda stage: REFERENCE_COUNTS[stage]["missing_cells"]
    )
    comparison["matches_reference"] = (
        comparison["row_count"].eq(comparison["official_reference_rows"])
        & comparison["missing_cells"].eq(comparison["official_reference_missing_cells"])
    )
    return comparison


def split_clean_orders(
    cleaned_orders: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create and verify the required cancellation-stratified 80/20 split."""

    train_orders, test_orders = train_test_split(
        cleaned_orders,
        test_size=0.2,
        random_state=42,
        stratify=cleaned_orders["cancelled"],
    )
    train_order_ids = set(train_orders["order_id"])
    test_order_ids = set(test_orders["order_id"])
    assert train_order_ids.isdisjoint(test_order_ids), (
        "Train and test sets must not share order IDs."
    )
    assert len(train_orders) + len(test_orders) == len(cleaned_orders), (
        "The train/test split lost or duplicated orders."
    )
    assert len(train_orders) == 9_568, "Training split must contain 9,568 orders."
    assert len(test_orders) == 2_392, "Test split must contain 2,392 orders."

    overall_rate = float(cleaned_orders["cancelled"].mean())
    train_rate = float(train_orders["cancelled"].mean())
    test_rate = float(test_orders["cancelled"].mean())
    assert abs(train_rate - overall_rate) <= 0.001, (
        "Training cancellation rate was not approximately preserved by stratification."
    )
    assert abs(test_rate - overall_rate) <= 0.001, (
        "Test cancellation rate was not approximately preserved by stratification."
    )

    split_summary = pd.DataFrame(
        [
            {
                "subset": "All cleaned orders",
                "rows": len(cleaned_orders),
                "cancelled_orders": int(cleaned_orders["cancelled"].sum()),
                "cancellation_rate": overall_rate,
            },
            {
                "subset": "Training",
                "rows": len(train_orders),
                "cancelled_orders": int(train_orders["cancelled"].sum()),
                "cancellation_rate": train_rate,
            },
            {
                "subset": "Test",
                "rows": len(test_orders),
                "cancelled_orders": int(test_orders["cancelled"].sum()),
                "cancellation_rate": test_rate,
            },
        ]
    )
    return train_orders, test_orders, split_summary


def build_processing_audit(
    cleaning_audit: pd.DataFrame,
    flagged_train: pd.DataFrame,
    flagged_test: pd.DataFrame,
    outlier_info: dict[str, float | int],
    imputed_train: pd.DataFrame,
    imputed_test: pd.DataFrame,
    imputation_info: dict[str, float | int | str],
) -> pd.DataFrame:
    """Append split-specific outlier and imputation evidence to cleaning records."""

    audit = cleaning_audit.copy()
    audit.insert(1, "subset", "All orders (pre-split)")
    later_records = pd.DataFrame(
        [
            {
                "stage": "After IQR outlier flagging",
                "subset": "Training",
                "row_count": len(flagged_train),
                "missing_cells": outlier_info["train_missing_cells"],
            },
            {
                "stage": "After IQR outlier flagging",
                "subset": "Test",
                "row_count": len(flagged_test),
                "missing_cells": outlier_info["test_missing_cells"],
            },
            {
                "stage": "After training-only imputation",
                "subset": "Training",
                "row_count": len(imputed_train),
                "missing_cells": imputation_info["train_missing_cells_after"],
            },
            {
                "stage": "After training-only imputation",
                "subset": "Test",
                "row_count": len(imputed_test),
                "missing_cells": imputation_info["test_missing_cells_after"],
            },
        ]
    )
    return pd.concat([audit, later_records], ignore_index=True)


def write_part_a_report(
    cleaning_audit: pd.DataFrame,
    comparison: pd.DataFrame,
    processing_audit: pd.DataFrame,
    split_summary: pd.DataFrame,
    outlier_info: dict[str, float | int],
    imputation_info: dict[str, float | int | str],
    analysis_results: PartAAnalysisResults,
    eda_results: EDAResults,
    statistical_results: StatisticalTestResults,
) -> None:
    """Write the consolidated Tasks 2-8 audit while preserving prior evidence."""

    iqr_statistics = pd.DataFrame(
        [
            {
                "source_subset": "Training only",
                "q1": outlier_info["q1"],
                "q3": outlier_info["q3"],
                "iqr": outlier_info["iqr"],
                "lower_fence": outlier_info["lower_fence"],
                "upper_fence": outlier_info["upper_fence"],
            }
        ]
    )
    outlier_counts = pd.DataFrame(
        [
            {"subset": "Training", "outlier_count": outlier_info["train_outlier_count"]},
            {"subset": "Test", "outlier_count": outlier_info["test_outlier_count"]},
        ]
    )
    imputation_values = pd.DataFrame(
        [
            {
                "column": "distance_km",
                "training_derived_value": imputation_info["distance_km_median"],
            },
            {
                "column": "prep_time_min",
                "training_derived_value": imputation_info["prep_time_min_median"],
            },
            {
                "column": "rider_load",
                "training_derived_value": imputation_info["rider_load_median"],
            },
            {
                "column": "weather",
                "training_derived_value": imputation_info["weather_mode"],
            },
        ]
    )
    missing_value_counts = pd.DataFrame(
        [
            {
                "subset": "Training",
                "missing_cells_before_imputation": imputation_info[
                    "train_missing_cells_before"
                ],
                "missing_cells_after_imputation": imputation_info[
                    "train_missing_cells_after"
                ],
            },
            {
                "subset": "Test",
                "missing_cells_before_imputation": imputation_info[
                    "test_missing_cells_before"
                ],
                "missing_cells_after_imputation": imputation_info[
                    "test_missing_cells_after"
                ],
            },
        ]
    )
    merge_verification = pd.DataFrame([analysis_results.merge_verification])
    numerical_agreement = pd.DataFrame(
        [
            {
                "comparison": "Per-city percentage above 60 minutes",
                "maximum_absolute_difference": analysis_results.agreement[
                    "per_city_percentage_max_abs_difference"
                ],
            },
            {
                "comparison": "City-by-weather mean delivery-time matrix",
                "maximum_absolute_difference": analysis_results.agreement[
                    "city_weather_matrix_max_abs_difference"
                ],
            },
        ]
    )
    hypothesis_summary = pd.DataFrame(
        [
            {
                "analysis": "Clear versus rain delivery time",
                "selected_test": statistical_results.weather_test["selected_test"],
                "p_value": statistical_results.weather_test["p_value"],
                "decision": statistical_results.weather_test["decision"],
            },
            {
                "analysis": "Delivery time across five cities",
                "selected_test": statistical_results.city_test["selected_test"],
                "p_value": statistical_results.city_test["p_value"],
                "decision": statistical_results.city_test["decision"],
            },
            {
                "analysis": "Payment mode and cancellation",
                "selected_test": statistical_results.chi_square_test["selected_test"],
                "p_value": statistical_results.chi_square_test["p_value"],
                "decision": statistical_results.chi_square_test["decision"],
            },
        ]
    )

    report = "\n".join(
        [
            "# Part A — Data Cleaning and Initial Audit",
            "",
            "> **Status: completed and locally verified.** This report covers cleaning, validation, preprocessing, merging, aggregation, NumPy vectorisation, exploratory analysis and statistical tests. Broader project and fresh-clone submission checks remain pending.",
            "",
            "## Cleaning audit (actual computed results)",
            "",
            cleaning_audit.to_markdown(index=False),
            "",
            "## Reference comparison",
            "",
            "The official reference values below are comparison targets only; the audit table above is calculated from the local raw file.",
            "",
            comparison.to_markdown(index=False),
            "",
            "## Cleaning and preprocessing audit",
            "",
            "Outlier flags preserve every row and basket value. Missing-cell totals cover distance, preparation time, rider load and weather.",
            "",
            processing_audit.to_markdown(index=False),
            "",
            "## Stratified train-test split",
            "",
            "The split uses `test_size=0.2`, `random_state=42` and `stratify=cleaned_orders[\"cancelled\"]`. Order-ID overlap and row-conservation assertions passed before preprocessing.",
            "",
            split_summary.to_markdown(index=False),
            "",
            "## IQR outlier flagging",
            "",
            "All quartiles and fences are calculated from training `order_value_inr` only, then applied unchanged to both subsets.",
            "",
            iqr_statistics.to_markdown(index=False),
            "",
            outlier_counts.to_markdown(index=False),
            "",
            "## Training-only imputation",
            "",
            "Numeric medians and the weather mode are calculated from training data only and applied to both subsets. Assertions confirm no missing values remain and that row counts, IDs, targets, flags and originally non-missing values are unchanged.",
            "",
            imputation_values.to_markdown(index=False),
            "",
            missing_value_counts.to_markdown(index=False),
            "",
            "## Merge verification",
            "",
            "Both joins are left joins with `validate=\"many_to_one\"`. The customer city is excluded before its join so the order city remains the analysis city.",
            "",
            merge_verification.to_markdown(index=False),
            "",
            "## Pandas city-and-weather aggregation",
            "",
            "`cancellation_rate` is a proportion between 0 and 1, not a percentage.",
            "",
            analysis_results.pandas_city_weather_summary.to_markdown(index=False),
            "",
            "## Pandas percentage of deliveries above 60 minutes",
            "",
            "`delivery_above_60_percentage` is a percentage: orders strictly above 60 minutes divided by total orders in that city, multiplied by 100.",
            "",
            analysis_results.pandas_city_over_60.to_markdown(index=False),
            "",
            "## NumPy vectorised results",
            "",
            analysis_results.numpy_city_over_60.to_markdown(index=False),
            "",
            analysis_results.numpy_city_weather_matrix.to_markdown(index=True),
            "",
            "## Pandas and NumPy numerical agreement",
            "",
            "Both comparisons use `atol=1e-6` and `rtol=0`.",
            "",
            numerical_agreement.to_markdown(index=False),
            "",
            "## Exploratory data analysis methodology",
            "",
            "Skewness and Pearson correlations below use only the imputed training dataset. Natural logs are calculated in temporary Series and do not overwrite stored columns. The data-quality table separately audits raw/intermediate defects with de-duplicated rows so its affected-row counts are not training EDA statistics.",
            "This is a synthetic capstone dataset. Its descriptive and inferential results document the generated data only and must not be presented as evidence about real customers, restaurants or Zomato operations.",
            "",
            "## Skewness and natural-log transformation",
            "",
            "Skewness is reported as computed. This automated report does not claim that a log transformation improves skewness unless a later student interpretation is supported by these values.",
            "",
            eda_results.skewness.to_markdown(index=False),
            "",
            "## Strongest Pearson correlations with delivery time",
            "",
            "Features are ranked by absolute coefficient, while `pearson_correlation` retains its signed direction. Correlation is descriptive: it neither proves causation nor establishes model suitability.",
            "",
            eda_results.top_correlations.to_markdown(index=False),
            "",
            "## Correlation columns considered and excluded",
            "",
            "Post-outcome fields, targets, identifiers and derived diagnostic fields are excluded from the correlation ranking. In particular, `refund_issued` is post-outcome and leaky for predictive modelling.",
            "",
            eda_results.correlation_scope.to_markdown(index=False),
            "",
            "## Data-quality assessment",
            "",
            f"Timeliness uses the official 2026-01-01 through 2026-04-30 23:59 window and reference date `{eda_results.timeliness_reference_date.strftime('%Y-%m-%d')}` for the future-timestamp check.",
            "",
            eda_results.data_quality.to_markdown(index=False),
            "",
            "## Task 8 statistical-test summary",
            "",
            "All Task 8 hypotheses, frequency tables, confidence interval, decisions and verification details are in the [statistical tests report](partA_statistical_tests.md). These tests use only `data/train_imputed.csv`; the held-out test set is not used.",
            "",
            hypothesis_summary.to_markdown(index=False),
            "",
            "## Validation",
            "",
            "All required post-cleaning, preprocessing, merge, aggregation, NumPy, Task 7 positivity/data-quality and Task 8 statistical-test assertions passed for this run.",
            "",
        ]
    )
    REPORT_PATH.write_text(report, encoding="utf-8")


def main() -> None:
    """Run Part A Tasks 2-8, print actual evidence and write both audit reports."""

    raw_orders = pd.read_csv("data/orders.csv", keep_default_na=False, na_values=[""])
    cleaned_orders, audit_records = clean_orders(raw_orders)
    validate_clean_orders(cleaned_orders)

    cleaning_audit = pd.DataFrame(audit_records)
    comparison = build_reference_comparison(cleaning_audit)
    train_orders, test_orders, split_summary = split_clean_orders(cleaned_orders)
    flagged_train, flagged_test, outlier_info = flag_outliers(train_orders, test_orders)
    imputed_train, imputed_test, imputation_info = impute_train_test(
        flagged_train, flagged_test
    )

    # Match the checkout bytes used by Part B's raw training-file SHA-256.
    flagged_train.to_csv(TRAIN_PATH, index=False, encoding="utf-8", lineterminator="\r\n")
    flagged_test.to_csv(TEST_PATH, index=False, encoding="utf-8", lineterminator="\r\n")
    imputed_train.to_csv(TRAIN_IMPUTED_PATH, index=False, encoding="utf-8", lineterminator="\r\n")
    imputed_test.to_csv(TEST_IMPUTED_PATH, index=False, encoding="utf-8", lineterminator="\r\n")

    # Task 5/6 intentionally reloads only the persisted imputed training dataset.
    analysis_train = pd.read_csv(TRAIN_IMPUTED_PATH)
    restaurants = pd.read_csv("data/restaurants.csv")
    customers = pd.read_csv("data/customers.csv")
    analysis_results = run_training_analysis(analysis_train, restaurants, customers)
    eda_results = run_training_eda(
        analysis_train,
        raw_orders,
        reference_date=pd.Timestamp("2026-12-05"),
    )
    statistical_results = run_training_statistical_tests(analysis_train)

    processing_audit = build_processing_audit(
        cleaning_audit,
        flagged_train,
        flagged_test,
        outlier_info,
        imputed_train,
        imputed_test,
        imputation_info,
    )

    print("Cleaning audit (actual computed results):")
    print(cleaning_audit.to_string(index=False))
    print(f"\nCleaned row count: {len(cleaned_orders)}")
    print("Data quality assertions: PASS")
    print("\nReference comparison:")
    print(comparison.to_string(index=False))
    print("\nStratified split summary:")
    print(split_summary.to_string(index=False))
    print("\nTraining-derived IQR statistics:")
    print(pd.DataFrame([outlier_info]).to_string(index=False))
    print("\nTraining-only imputation values:")
    print(pd.DataFrame([imputation_info]).to_string(index=False))
    print("\nMerge verification:")
    print(pd.DataFrame([analysis_results.merge_verification]).to_string(index=False))
    print("\nPandas city-and-weather aggregation:")
    print(analysis_results.pandas_city_weather_summary.to_string(index=False))
    print("\nPandas per-city delivery percentage above 60 minutes:")
    print(analysis_results.pandas_city_over_60.to_string(index=False))
    print("\nNumPy per-city delivery percentage above 60 minutes:")
    print(analysis_results.numpy_city_over_60.to_string(index=False))
    print("\nNumPy city-by-weather mean delivery-time matrix:")
    print(analysis_results.numpy_city_weather_matrix.to_string())
    print("\nPandas/NumPy maximum absolute differences:")
    print(pd.DataFrame([analysis_results.agreement]).to_string(index=False))
    print("\nTraining-only skewness results:")
    print(eda_results.skewness.to_string(index=False))
    print("\nStrongest training-only Pearson correlations with delivery time:")
    print(eda_results.top_correlations.to_string(index=False))
    print("\nRaw/intermediate data-quality assessment:")
    print(eda_results.data_quality.to_string(index=False))
    print("\nWeather normality results:")
    print(statistical_results.normality_results.to_string(index=False))
    print("\nWeather comparison descriptive statistics:")
    print(statistical_results.weather_descriptive_statistics.to_string(index=False))
    print("\nSelected weather comparison:")
    print(pd.DataFrame([statistical_results.weather_test]).to_string(index=False))
    print("\nCity comparison descriptive statistics:")
    print(statistical_results.city_descriptive_statistics.to_string(index=False))
    print("\nSelected city comparison:")
    print(pd.DataFrame([statistical_results.city_test]).to_string(index=False))
    print("\nPayment-mode/cancellation observed frequencies:")
    print(statistical_results.observed_contingency.to_string())
    print("\nPayment-mode/cancellation expected frequencies:")
    print(statistical_results.expected_contingency.to_string())
    print("\nChi-square test:")
    print(pd.DataFrame([statistical_results.chi_square_test]).to_string(index=False))
    print("\nMean delivery-time confidence interval:")
    print(pd.DataFrame([statistical_results.confidence_interval]).to_string(index=False))
    print("\nTask 8 verification:")
    print(pd.DataFrame([statistical_results.verification]).to_string(index=False))

    write_statistical_report(statistical_results, STATISTICAL_REPORT_PATH)

    write_part_a_report(
        cleaning_audit,
        comparison,
        processing_audit,
        split_summary,
        outlier_info,
        imputation_info,
        analysis_results,
        eda_results,
        statistical_results,
    )
    print(f"\nSaved flagged datasets: {TRAIN_PATH}, {TEST_PATH}")
    print(f"Saved imputed datasets: {TRAIN_IMPUTED_PATH}, {TEST_IMPUTED_PATH}")
    print(f"Wrote Part A audit report: {REPORT_PATH}")
    print(f"Wrote Part A statistical-tests report: {STATISTICAL_REPORT_PATH}")


if __name__ == "__main__":
    main()
