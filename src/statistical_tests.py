"""Reusable Part A Task 8 statistical tests for imputed training orders only.

The functions in this module do not read files or use the held-out test set.
The runner supplies ``data/train_imputed.csv`` after the earlier Part A checks
have completed, then writes the returned actual results to Markdown.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import sqrt
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from src.analysis import CITY_ORDER


ALPHA = 0.05
RANDOM_SEED = 42
NORMALITY_SAMPLE_SIZE = 500
EXPECTED_TRAINING_ROWS = 9_568
WEATHER_COMPARISON_GROUPS = ("clear", "rain")
REQUIRED_COLUMNS = (
    "order_id",
    "delivery_time_min",
    "weather",
    "city",
    "payment_mode",
    "cancelled",
)


@dataclass(frozen=True)
class StatisticalTestResults:
    """Actual tables, statistics and assertion facts from Part A Task 8."""

    normality_results: pd.DataFrame
    weather_descriptive_statistics: pd.DataFrame
    weather_test: dict[str, str | float | bool]
    city_descriptive_statistics: pd.DataFrame
    city_test: dict[str, str | float | bool]
    observed_contingency: pd.DataFrame
    expected_contingency: pd.DataFrame
    chi_square_test: dict[str, str | float | int | bool]
    confidence_interval: dict[str, float | int | str]
    verification: dict[str, int | bool]


def _decision(p_value: float, alpha: float = ALPHA) -> str:
    """Return a consistent hypothesis-test decision for a valid p-value."""

    assert np.isfinite(p_value), "A hypothesis-test p-value must be finite."
    assert 0.0 <= p_value <= 1.0, "A hypothesis-test p-value must be in [0, 1]."
    return "Reject H0" if p_value < alpha else "Fail to reject H0"


def _assert_test_result(statistic: float, p_value: float, decision: str) -> None:
    """Assert finite test output and that the recorded decision follows alpha."""

    assert np.isfinite(statistic), "A hypothesis-test statistic must be finite."
    expected_decision = _decision(p_value)
    assert decision == expected_decision, (
        "The recorded decision must follow the p-value and alpha=0.05."
    )


def validate_statistical_training_data(train: pd.DataFrame) -> None:
    """Assert the fixed, imputed training-only input expected by Task 8."""

    missing_columns = set(REQUIRED_COLUMNS).difference(train.columns)
    assert not missing_columns, (
        f"Imputed training data is missing Task 8 columns: {sorted(missing_columns)}."
    )
    assert len(train) == EXPECTED_TRAINING_ROWS, (
        "Task 8 must use all 9,568 rows in data/train_imputed.csv."
    )
    assert train.loc[:, REQUIRED_COLUMNS].notna().all().all(), (
        "Task 8 requires no missing order ID, delivery, weather, city, payment or target values."
    )
    assert train["order_id"].is_unique, "Training order IDs must be unique."
    assert set(train["city"].unique()) == set(CITY_ORDER), (
        "Task 8 requires exactly the five expected cities in the training data."
    )
    assert np.isfinite(train["delivery_time_min"]).all(), (
        "Delivery times must be finite for Task 8."
    )


def _describe_groups(
    train: pd.DataFrame, group_column: str, group_order: tuple[str, ...]
) -> pd.DataFrame:
    """Return full-group n, mean, median and sample standard deviation."""

    description = (
        train.groupby(group_column, observed=True)["delivery_time_min"]
        .agg(n="size", mean="mean", median="median", standard_deviation="std")
        .reindex(group_order)
        .reset_index()
    )
    assert description["n"].notna().all() and description["n"].gt(0).all(), (
        f"Each required {group_column} group must contain at least one training order."
    )
    assert description[["mean", "median", "standard_deviation"]].notna().all().all(), (
        f"Each required {group_column} group must have finite descriptive statistics."
    )
    description["n"] = description["n"].astype(int)
    return description


def sample_weather_for_normality(
    train: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Draw the required independent 500-row clear and rain samples.

    These samples are used only for the Shapiro-Wilk normality checks. The later
    weather comparison intentionally uses the full clear and rain training groups.
    """

    clear_orders = train.loc[train["weather"].eq("clear")]
    rain_orders = train.loc[train["weather"].eq("rain")]
    assert len(clear_orders) >= NORMALITY_SAMPLE_SIZE, (
        "The clear-weather group needs at least 500 rows for the normality sample."
    )
    assert len(rain_orders) >= NORMALITY_SAMPLE_SIZE, (
        "The rain-weather group needs at least 500 rows for the normality sample."
    )

    clear_sample = clear_orders.sample(
        n=NORMALITY_SAMPLE_SIZE, replace=False, random_state=RANDOM_SEED
    )
    rain_sample = rain_orders.sample(
        n=NORMALITY_SAMPLE_SIZE, replace=False, random_state=RANDOM_SEED
    )
    for label, sample in (("clear", clear_sample), ("rain", rain_sample)):
        assert len(sample) == NORMALITY_SAMPLE_SIZE, (
            f"The {label}-weather normality sample must contain exactly 500 rows."
        )
        assert sample["order_id"].is_unique, (
            f"The {label}-weather normality sample contains duplicate order IDs."
        )
    return clear_sample, rain_sample


def run_weather_normality_tests(
    clear_sample: pd.DataFrame, rain_sample: pd.DataFrame
) -> pd.DataFrame:
    """Run Shapiro-Wilk separately on the required 500-row weather samples."""

    records: list[dict[str, str | float | int]] = []
    for weather, sample in (("clear", clear_sample), ("rain", rain_sample)):
        statistic, p_value = stats.shapiro(sample["delivery_time_min"])
        statistic = float(statistic)
        p_value = float(p_value)
        decision = _decision(p_value)
        _assert_test_result(statistic, p_value, decision)
        records.append(
            {
                "weather": weather,
                "sample_size": len(sample),
                "null_hypothesis": (
                    "H0: sampled delivery_time_min values are consistent with a normal distribution."
                ),
                "alternative_hypothesis": (
                    "H1: sampled delivery_time_min values are not consistent with a normal distribution."
                ),
                "shapiro_w_statistic": statistic,
                "p_value": p_value,
                "alpha": ALPHA,
                "decision": decision,
            }
        )
    normality = pd.DataFrame(records)
    assert normality["sample_size"].eq(NORMALITY_SAMPLE_SIZE).all(), (
        "Both Shapiro-Wilk samples must contain exactly 500 observations."
    )
    return normality


def compare_weather_delivery_times(
    train: pd.DataFrame, normality_results: pd.DataFrame
) -> tuple[pd.DataFrame, dict[str, str | float | bool]]:
    """Select Welch's t-test or Mann-Whitney U from the normality evidence."""

    weather_statistics = _describe_groups(train, "weather", WEATHER_COMPARISON_GROUPS)
    clear_values = train.loc[train["weather"].eq("clear"), "delivery_time_min"]
    rain_values = train.loc[train["weather"].eq("rain"), "delivery_time_min"]
    both_samples_fail_to_reject_normality = bool(
        normality_results["decision"].eq("Fail to reject H0").all()
    )

    if both_samples_fail_to_reject_normality:
        statistic, p_value = stats.ttest_ind(
            clear_values, rain_values, equal_var=False
        )
        test_name = "Welch independent two-sample t-test"
        null_hypothesis = (
            "H0: clear- and rain-weather orders have equal population mean delivery times."
        )
        alternative_hypothesis = (
            "H1: clear- and rain-weather orders have different population mean delivery times."
        )
        selection_justification = (
            "Both 500-row Shapiro-Wilk samples fail to reject normality at alpha=0.05; "
            "therefore the parametric comparison is used. Welch's version avoids assuming equal variances."
        )
    else:
        statistic, p_value = stats.mannwhitneyu(
            clear_values, rain_values, alternative="two-sided"
        )
        test_name = "Two-sided Mann-Whitney U test"
        null_hypothesis = (
            "H0: clear- and rain-weather delivery-time distributions are the same."
        )
        alternative_hypothesis = (
            "H1: clear- and rain-weather delivery-time distributions differ."
        )
        selection_justification = (
            "At least one 500-row Shapiro-Wilk sample rejects normality at alpha=0.05; "
            "therefore the two-sided Mann-Whitney U comparison is used."
        )

    statistic = float(statistic)
    p_value = float(p_value)
    decision = _decision(p_value)
    _assert_test_result(statistic, p_value, decision)
    assert (test_name == "Welch independent two-sample t-test") == (
        both_samples_fail_to_reject_normality
    ), "Weather-test selection must follow the normality decisions."

    if test_name.startswith("Welch"):
        business_sentence = (
            "The data provide evidence of a clear-versus-rain difference in mean delivery "
            "time." if decision == "Reject H0" else
            "The data do not provide sufficient evidence of a clear-versus-rain difference "
            "in mean delivery time."
        )
    else:
        business_sentence = (
            "The data provide evidence that clear- and rain-weather delivery-time ranks or "
            "distributions differ; this is not, by itself, a direct test of mean equality."
            if decision == "Reject H0" else
            "The data do not provide sufficient evidence that clear- and rain-weather delivery-time "
            "ranks or distributions differ; this is not a direct test of mean equality."
        )

    return weather_statistics, {
        "comparison": "Clear versus rain weather",
        "selected_test": test_name,
        "selection_justification": selection_justification,
        "null_hypothesis": null_hypothesis,
        "alternative_hypothesis": alternative_hypothesis,
        "statistic": statistic,
        "p_value": p_value,
        "alpha": ALPHA,
        "decision": decision,
        "business_sentence": business_sentence,
        "normality_supported_parametric_test": both_samples_fail_to_reject_normality,
    }


def compare_city_delivery_times(
    train: pd.DataFrame, weather_test: dict[str, str | float | bool]
) -> tuple[pd.DataFrame, dict[str, str | float | bool]]:
    """Select one-way ANOVA or Kruskal-Wallis using Task 8.1's evidence."""

    city_statistics = _describe_groups(train, "city", CITY_ORDER)
    city_groups = [
        train.loc[train["city"].eq(city), "delivery_time_min"] for city in CITY_ORDER
    ]
    normality_supports_parametric_test = bool(
        weather_test["normality_supported_parametric_test"]
    )

    if normality_supports_parametric_test:
        statistic, p_value = stats.f_oneway(*city_groups)
        test_name = "One-way ANOVA"
        null_hypothesis = (
            "H0: all five city population mean delivery times are equal."
        )
        alternative_hypothesis = (
            "H1: at least one city population mean delivery time differs."
        )
        selection_justification = (
            "The two weather normality samples in Task 8.1 both fail to reject normality, "
            "so the requested parametric ANOVA path is used. This weather evidence does not "
            "independently establish city-level normality or equal variances."
        )
    else:
        statistic, p_value = stats.kruskal(*city_groups)
        test_name = "Kruskal-Wallis test"
        null_hypothesis = (
            "H0: the five city delivery-time distributions are the same."
        )
        alternative_hypothesis = (
            "H1: at least one city delivery-time distribution differs."
        )
        selection_justification = (
            "The Task 8.1 weather normality evidence argues against the parametric path, "
            "so the requested Kruskal-Wallis path is used. The result concerns ranks or "
            "distributions, not a direct test of equal means."
        )

    statistic = float(statistic)
    p_value = float(p_value)
    decision = _decision(p_value)
    _assert_test_result(statistic, p_value, decision)
    assert (test_name == "One-way ANOVA") == normality_supports_parametric_test, (
        "City-test selection must follow the Task 8.1 normality evidence."
    )

    if test_name == "One-way ANOVA":
        business_sentence = (
            "The data provide evidence that at least one city's mean delivery time differs; "
            "a post-hoc comparison would be needed to identify which cities."
            if decision == "Reject H0" else
            "The data do not provide sufficient evidence that the five cities' mean delivery "
            "times differ."
        )
    else:
        business_sentence = (
            "The data provide evidence that at least one city's delivery-time ranks or "
            "distributions differ; this is not, by itself, a direct test of mean equality and "
            "no post-hoc test is run here."
            if decision == "Reject H0" else
            "The data do not provide sufficient evidence that the five cities' delivery-time "
            "ranks or distributions differ; this is not a direct test of mean equality."
        )

    return city_statistics, {
        "comparison": "Delivery time across five cities",
        "selected_test": test_name,
        "selection_justification": selection_justification,
        "null_hypothesis": null_hypothesis,
        "alternative_hypothesis": alternative_hypothesis,
        "statistic": statistic,
        "p_value": p_value,
        "alpha": ALPHA,
        "decision": decision,
        "business_sentence": business_sentence,
        "normality_supported_parametric_test": normality_supports_parametric_test,
    }


def test_payment_mode_cancellation_independence(
    train: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, str | float | int | bool]]:
    """Run the required chi-square payment-mode/cancellation independence test."""

    observed = pd.crosstab(train["payment_mode"], train["cancelled"])
    observed = observed.reindex(columns=[0, 1], fill_value=0)
    observed.index.name = "payment_mode"
    observed.columns.name = "cancelled"
    assert observed.shape == (4, 2), (
        "The training data must contain four payment modes and both cancellation outcomes."
    )

    chi_square, p_value, degrees_of_freedom, expected_values = stats.chi2_contingency(
        observed
    )
    expected = pd.DataFrame(
        expected_values, index=observed.index, columns=observed.columns
    )
    expected.index.name = "payment_mode"
    expected.columns.name = "cancelled"

    observed_total = int(observed.to_numpy().sum())
    expected_total = float(expected.to_numpy().sum())
    assert observed_total == EXPECTED_TRAINING_ROWS, (
        "Observed contingency frequencies must total 9,568 training orders."
    )
    assert np.isclose(expected_total, EXPECTED_TRAINING_ROWS), (
        "Expected contingency frequencies must total 9,568 training orders."
    )

    chi_square = float(chi_square)
    p_value = float(p_value)
    decision = _decision(p_value)
    _assert_test_result(chi_square, p_value, decision)
    expected_frequency_adequate = bool((expected.to_numpy() >= 5).all())
    if decision == "Reject H0":
        business_sentence = (
            "The data provide evidence of an association between payment mode and cancellation; "
            "this association does not prove that payment mode causes cancellation."
        )
    else:
        business_sentence = (
            "The data do not provide sufficient evidence of an association between payment mode "
            "and cancellation; this result does not prove that payment mode has no causal effect."
        )

    return observed, expected, {
        "comparison": "Payment mode and cancellation",
        "selected_test": "Chi-square test of independence",
        "null_hypothesis": "H0: payment_mode and cancelled are independent.",
        "alternative_hypothesis": "H1: payment_mode and cancelled are associated.",
        "chi_square_statistic": chi_square,
        "degrees_of_freedom": int(degrees_of_freedom),
        "p_value": p_value,
        "alpha": ALPHA,
        "decision": decision,
        "observed_total": observed_total,
        "expected_total": expected_total,
        "minimum_expected_frequency": float(expected.to_numpy().min()),
        "all_expected_frequencies_at_least_5": expected_frequency_adequate,
        "business_sentence": business_sentence,
    }


def calculate_mean_delivery_confidence_interval(train: pd.DataFrame) -> dict[str, float | int | str]:
    """Calculate the required 95% mean-ETA interval using 1.96 times s/sqrt(n)."""

    delivery_times = train["delivery_time_min"]
    n = len(delivery_times)
    mean = float(delivery_times.mean())
    sample_standard_deviation = float(delivery_times.std(ddof=1))
    standard_error = sample_standard_deviation / sqrt(n)
    critical_value = 1.96
    margin_of_error = critical_value * standard_error
    lower_bound = mean - margin_of_error
    upper_bound = mean + margin_of_error

    values = np.asarray(
        [mean, sample_standard_deviation, standard_error, margin_of_error, lower_bound, upper_bound]
    )
    assert np.isfinite(values).all(), "Confidence-interval values must all be finite."
    assert lower_bound <= mean <= upper_bound, (
        "The mean must lie inside its confidence interval."
    )
    assert lower_bound < upper_bound, "Confidence interval lower bound must be below upper bound."
    return {
        "confidence_level": "95%",
        "n": n,
        "mean_delivery_time_min": mean,
        "sample_standard_deviation_ddof_1": sample_standard_deviation,
        "standard_error": standard_error,
        "critical_value": critical_value,
        "margin_of_error": margin_of_error,
        "lower_bound": lower_bound,
        "upper_bound": upper_bound,
    }


def run_training_statistical_tests(train: pd.DataFrame) -> StatisticalTestResults:
    """Run all four Task 8 analyses on imputed training data and assert validity."""

    validate_statistical_training_data(train)
    clear_sample, rain_sample = sample_weather_for_normality(train)
    normality_results = run_weather_normality_tests(clear_sample, rain_sample)
    weather_statistics, weather_test = compare_weather_delivery_times(
        train, normality_results
    )
    city_statistics, city_test = compare_city_delivery_times(train, weather_test)
    observed, expected, chi_square_test = test_payment_mode_cancellation_independence(train)
    confidence_interval = calculate_mean_delivery_confidence_interval(train)

    verification = {
        "training_rows": len(train),
        "normality_clear_sample_rows": len(clear_sample),
        "normality_rain_sample_rows": len(rain_sample),
        "normality_clear_order_ids_unique": bool(clear_sample["order_id"].is_unique),
        "normality_rain_order_ids_unique": bool(rain_sample["order_id"].is_unique),
        "five_cities_present": bool(set(train["city"].unique()) == set(CITY_ORDER)),
        "observed_contingency_total": int(observed.to_numpy().sum()),
        "expected_contingency_total_matches_training_rows": bool(
            np.isclose(expected.to_numpy().sum(), len(train))
        ),
        "confidence_interval_valid": bool(
            confidence_interval["lower_bound"]
            <= confidence_interval["mean_delivery_time_min"]
            <= confidence_interval["upper_bound"]
        ),
    }
    assert all(verification.values()), "A Task 8 verification assertion failed."
    return StatisticalTestResults(
        normality_results=normality_results,
        weather_descriptive_statistics=weather_statistics,
        weather_test=weather_test,
        city_descriptive_statistics=city_statistics,
        city_test=city_test,
        observed_contingency=observed,
        expected_contingency=expected,
        chi_square_test=chi_square_test,
        confidence_interval=confidence_interval,
        verification=verification,
    )


def _markdown_table(frame: pd.DataFrame, *, index: bool = False) -> str:
    """Render a numerical DataFrame with enough precision for an audit report."""

    return frame.to_markdown(index=index, floatfmt=".12g")


def write_statistical_report(results: StatisticalTestResults, path: Path) -> None:
    """Write the actual Task 8 evidence, decisions and scope limitations to Markdown."""

    weather_test = pd.DataFrame([results.weather_test]).drop(
        columns=["normality_supported_parametric_test"]
    )
    city_test = pd.DataFrame([results.city_test]).drop(
        columns=["normality_supported_parametric_test"]
    )
    chi_square_test = pd.DataFrame([results.chi_square_test])
    confidence_interval = pd.DataFrame([results.confidence_interval])
    expected_adequacy = pd.DataFrame(
        [
            {
                "minimum_expected_frequency": results.chi_square_test[
                    "minimum_expected_frequency"
                ],
                "all_expected_frequencies_at_least_5": results.chi_square_test[
                    "all_expected_frequencies_at_least_5"
                ],
                "assessment": (
                    "The usual expected-frequency check is satisfied."
                    if results.chi_square_test["all_expected_frequencies_at_least_5"]
                    else "At least one expected frequency is below 5; interpret the chi-square approximation cautiously."
                ),
            }
        ]
    )

    report = "\n".join(
        [
            "# Part A — Statistical Hypothesis Tests and Confidence Interval",
            "",
            "> **Status: completed and locally verified.** Broader project and fresh-clone submission checks remain pending.",
            "> Every statistic below uses only `data/train_imputed.csv` (9,568 rows). The held-out test set is never read for Task 8.",
            "",
            "## Methodology and scope",
            "",
            "All hypothesis tests use alpha = 0.05. Shapiro-Wilk uses reproducible, without-replacement 500-row samples from clear and rain groups (`random_state=42`); the selected weather comparison and all other analyses use their stated full training groups. Failing to reject normality does not prove that a group is normal.",
            "The data are synthetic. These results describe the generated training orders only; they do not establish real-world customer behaviour, operational effects or causation.",
            "",
            "## 1. Weather normality checks and delivery-time comparison",
            "",
            "### Shapiro-Wilk normality checks",
            "",
            _markdown_table(results.normality_results),
            "",
            "### Full clear and rain descriptive statistics",
            "",
            _markdown_table(results.weather_descriptive_statistics),
            "",
            "### Selected weather comparison",
            "",
            _markdown_table(weather_test),
            "",
            str(results.weather_test["business_sentence"]),
            "",
            "A Type I error in this weather comparison would be concluding that clear and rain weather differ when the selected test's null hypothesis is actually true. A Type II error would be failing to detect a clear-versus-rain difference when such a difference truly exists.",
            "",
            "## 2. City delivery-time comparison",
            "",
            "The selection below follows the Task 8.1 normality evidence as required. Weather-group evidence does not independently establish normality in every city or equal city variances.",
            "No post-hoc city comparison is run here; an omnibus result alone does not identify a specific city pair.",
            "",
            "### Full five-city descriptive statistics",
            "",
            _markdown_table(results.city_descriptive_statistics),
            "",
            "### Selected city comparison",
            "",
            _markdown_table(city_test),
            "",
            str(results.city_test["business_sentence"]),
            "",
            "## 3. Payment mode and cancellation",
            "",
            "### Observed frequency table",
            "",
            _markdown_table(results.observed_contingency, index=True),
            "",
            "### Expected frequency table under independence",
            "",
            _markdown_table(results.expected_contingency, index=True),
            "",
            _markdown_table(chi_square_test),
            "",
            _markdown_table(expected_adequacy),
            "",
            f"{results.chi_square_test['business_sentence']} "
            "The chi-square test does not control for other factors, such as order value and "
            "customer behaviour, so an observed association alone cannot establish causation.",
            "",
            "## 4. 95% confidence interval for mean delivery time",
            "",
            "The interval is calculated exactly as x̄ ± 1.96 × s / √n, with sample standard deviation `ddof=1`.",
            "",
            _markdown_table(confidence_interval),
            "",
            "If this sampling procedure were repeated many times, about 95% of intervals constructed this way would contain the fixed population mean delivery time. This interval does not contain 95% of individual deliveries and does not assign a 95% probability to the already-fixed population mean.",
            "",
            "## Automated verification",
            "",
            _markdown_table(pd.DataFrame([results.verification])),
            "",
            "The tables are automated numerical evidence. Any further business interpretation should remain the student's own analysis and must not turn association into causation.",
            "",
        ]
    )
    path.write_text(report, encoding="utf-8")
