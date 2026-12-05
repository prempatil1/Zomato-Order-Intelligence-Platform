"""Reusable Part A analysis helpers for merged imputed training orders.

These functions intentionally analyse only the imputed training dataset. They do
not clean, split, flag outliers, impute, or use held-out test data.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


CITY_ORDER = ("Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune")
WEATHER_ORDER = ("clear", "rain", "heavy_rain")
EDA_NUMERIC_FEATURES = (
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "promo_used",
)
EDA_EXCLUDED_COLUMNS = {
    "delivery_time_min": "ETA target being analysed; a target cannot be its own feature.",
    "order_id": "Identifier, not an operational measurement.",
    "customer_id": "Identifier, not an operational measurement.",
    "restaurant_id": "Identifier, not an operational measurement.",
    "order_ts": "Timestamp text/datetime; excluded from the numeric Pearson ranking.",
    "city": "Categorical city label; excluded from the numeric Pearson ranking.",
    "weather": "Categorical weather label; excluded from the numeric Pearson ranking.",
    "payment_mode": "Categorical payment label; excluded from the numeric Pearson ranking.",
    "cancelled": "Post-order outcome label and a target in later classification.",
    "refund_issued": "Recorded after the order outcome; explicitly post-outcome and leaky.",
    "is_value_outlier": "Training-derived diagnostic flag, not an original order feature.",
}


@dataclass(frozen=True)
class PartAAnalysisResults:
    """Tables, matrices and verification facts produced by Tasks 5 and 6."""

    merged_orders: pd.DataFrame
    merge_verification: dict[str, int | bool]
    pandas_city_weather_summary: pd.DataFrame
    pandas_city_over_60: pd.DataFrame
    numpy_city_over_60: pd.DataFrame
    numpy_city_weather_matrix: pd.DataFrame
    agreement: dict[str, float]


@dataclass(frozen=True)
class EDAResults:
    """Training-only numerical EDA and raw-data quality audit evidence."""

    skewness: pd.DataFrame
    top_correlations: pd.DataFrame
    correlation_scope: pd.DataFrame
    data_quality: pd.DataFrame
    timeliness_reference_date: pd.Timestamp


def merge_training_orders(
    train: pd.DataFrame, restaurants: pd.DataFrame, customers: pd.DataFrame
) -> tuple[pd.DataFrame, dict[str, int | bool]]:
    """Left-join restaurant and customer attributes onto imputed training orders.

    ``validate="many_to_one"`` makes pandas raise if either lookup table contains
    duplicate keys that would duplicate orders. The customer city is dropped before
    its join so the original city recorded on each order remains the analysis city.
    """

    input_order_ids = train["order_id"].copy()
    input_cities = train["city"].copy()
    input_row_count = len(train)

    restaurant_merged = train.merge(
        restaurants,
        how="left",
        on="restaurant_id",
        indicator="_merge_restaurant",
        validate="many_to_one",
    )
    assert not restaurant_merged["_merge_restaurant"].eq("left_only").any(), (
        "Some training orders have no matching restaurant."
    )
    assert len(restaurant_merged) == input_row_count, (
        "Restaurant merge changed the number of training orders."
    )

    customers_without_city = customers.drop(columns=["city"])
    merged = restaurant_merged.merge(
        customers_without_city,
        how="left",
        on="customer_id",
        indicator="_merge_customer",
        validate="many_to_one",
    )
    assert not merged["_merge_customer"].eq("left_only").any(), (
        "Some training orders have no matching customer."
    )
    assert len(merged) == input_row_count, "Customer merge changed the training row count."
    assert merged["order_id"].equals(input_order_ids), (
        "Merge changed or reordered training order IDs."
    )
    assert merged["order_id"].is_unique, "Merged training order IDs must remain unique."
    assert "city" in merged.columns, "Original order city column is missing after merges."
    assert merged["city"].equals(input_cities), (
        "Original order city values changed during merges."
    )

    verification: dict[str, int | bool] = {
        "input_training_rows": input_row_count,
        "rows_after_restaurant_merge": len(restaurant_merged),
        "rows_after_customer_merge": len(merged),
        "restaurant_left_only_rows": int(
            restaurant_merged["_merge_restaurant"].eq("left_only").sum()
        ),
        "customer_left_only_rows": int(merged["_merge_customer"].eq("left_only").sum()),
        "order_ids_unique": bool(merged["order_id"].is_unique),
        "order_city_preserved": bool(merged["city"].equals(input_cities)),
    }
    return merged, verification


def pandas_aggregations(
    merged_orders: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Calculate the required city/weather and per-city Pandas summaries."""

    city_weather_summary = (
        merged_orders.groupby(["city", "weather"], observed=True)
        .agg(
            mean_delivery_time_min=("delivery_time_min", "mean"),
            order_count=("order_id", "size"),
            cancellation_rate=("cancelled", "mean"),
        )
        .reindex(pd.MultiIndex.from_product([CITY_ORDER, WEATHER_ORDER], names=["city", "weather"]))
        .reset_index()
    )
    assert city_weather_summary["order_count"].notna().all(), (
        "Every required city-weather group must be present."
    )
    assert city_weather_summary["order_count"].gt(0).all(), (
        "Every required city-weather group must have a nonzero denominator."
    )
    city_weather_summary["order_count"] = city_weather_summary["order_count"].astype(int)

    city_summary = (
        merged_orders.assign(_delivery_above_60=merged_orders["delivery_time_min"].gt(60))
        .groupby("city", observed=True)
        .agg(
            orders_above_60=("_delivery_above_60", "sum"),
            city_order_count=("order_id", "size"),
        )
        .reindex(CITY_ORDER)
    )
    assert city_summary["city_order_count"].notna().all(), (
        "Every required city must be present in the training data."
    )
    assert city_summary["city_order_count"].gt(0).all(), (
        "Every city percentage must have a nonzero denominator."
    )
    city_summary["orders_above_60"] = city_summary["orders_above_60"].astype(int)
    city_summary["city_order_count"] = city_summary["city_order_count"].astype(int)
    city_summary["delivery_above_60_percentage"] = (
        city_summary["orders_above_60"] / city_summary["city_order_count"] * 100.0
    )
    return city_weather_summary, city_summary.reset_index()


def numpy_vectorised_aggregations(
    merged_orders: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Calculate Part A summaries with NumPy masks, broadcasting and axes only.

    City masks have shape ``(5, n_orders)`` and weather masks have shape
    ``(3, n_orders)``. Broadcasting produces a ``(5, 3, n_orders)`` membership
    cube; summing on axis 2 yields the requested 5-by-3 result without iterating
    through individual rows.
    """

    delivery_times = merged_orders["delivery_time_min"].to_numpy(dtype=float)
    cities = merged_orders["city"].to_numpy(dtype=str)
    weather = merged_orders["weather"].to_numpy(dtype=str)
    city_labels = np.asarray(CITY_ORDER)
    weather_labels = np.asarray(WEATHER_ORDER)

    assert set(np.unique(cities)) == set(CITY_ORDER), "Expected exactly five cities."
    assert set(np.unique(weather)) == set(WEATHER_ORDER), (
        "Expected exactly three weather categories."
    )

    city_masks = city_labels[:, np.newaxis] == cities[np.newaxis, :]
    weather_masks = weather_labels[:, np.newaxis] == weather[np.newaxis, :]
    city_counts = city_masks.sum(axis=1)
    assert np.all(city_counts > 0), "Every city needs a nonzero order denominator."

    above_60_counts = (city_masks & (delivery_times[np.newaxis, :] > 60)).sum(axis=1)
    above_60_percentages = above_60_counts / city_counts * 100.0
    numpy_city_over_60 = pd.DataFrame(
        {
            "city": city_labels,
            "orders_above_60": above_60_counts.astype(int),
            "city_order_count": city_counts.astype(int),
            "delivery_above_60_percentage": above_60_percentages,
        }
    )

    city_weather_masks = city_masks[:, np.newaxis, :] & weather_masks[np.newaxis, :, :]
    city_weather_counts = city_weather_masks.sum(axis=2)
    assert np.all(city_weather_counts > 0), (
        "Every city-weather group needs a nonzero order denominator."
    )
    delivery_sums = np.where(
        city_weather_masks, delivery_times[np.newaxis, np.newaxis, :], 0.0
    ).sum(axis=2)
    city_weather_means = delivery_sums / city_weather_counts
    numpy_city_weather_matrix = pd.DataFrame(
        city_weather_means,
        index=pd.Index(CITY_ORDER, name="city"),
        columns=pd.Index(WEATHER_ORDER, name="weather"),
    )
    return numpy_city_over_60, numpy_city_weather_matrix


def compare_pandas_and_numpy(
    pandas_city_weather_summary: pd.DataFrame,
    pandas_city_over_60: pd.DataFrame,
    numpy_city_over_60: pd.DataFrame,
    numpy_city_weather_matrix: pd.DataFrame,
) -> dict[str, float]:
    """Assert exact-order numerical agreement to absolute tolerance 1e-6."""

    pandas_percentages = pandas_city_over_60.set_index("city").loc[
        list(CITY_ORDER), "delivery_above_60_percentage"
    ].to_numpy(dtype=float)
    numpy_percentages = numpy_city_over_60.set_index("city").loc[
        list(CITY_ORDER), "delivery_above_60_percentage"
    ].to_numpy(dtype=float)
    pandas_matrix = (
        pandas_city_weather_summary.pivot(
            index="city", columns="weather", values="mean_delivery_time_min"
        )
        .reindex(index=CITY_ORDER, columns=WEATHER_ORDER)
        .to_numpy(dtype=float)
    )
    numpy_matrix = numpy_city_weather_matrix.loc[
        list(CITY_ORDER), list(WEATHER_ORDER)
    ].to_numpy(dtype=float)

    assert np.allclose(numpy_percentages, pandas_percentages, atol=1e-6, rtol=0), (
        "NumPy and Pandas per-city percentages disagree beyond 1e-6."
    )
    assert np.allclose(numpy_matrix, pandas_matrix, atol=1e-6, rtol=0), (
        "NumPy and Pandas city-weather mean matrix disagree beyond 1e-6."
    )
    return {
        "per_city_percentage_max_abs_difference": float(
            np.max(np.abs(numpy_percentages - pandas_percentages))
        ),
        "city_weather_matrix_max_abs_difference": float(
            np.max(np.abs(numpy_matrix - pandas_matrix))
        ),
    }


def run_training_analysis(
    train: pd.DataFrame, restaurants: pd.DataFrame, customers: pd.DataFrame
) -> PartAAnalysisResults:
    """Run the full reusable Tasks 5-6 analysis on imputed training data only."""

    merged_orders, merge_verification = merge_training_orders(train, restaurants, customers)
    pandas_city_weather_summary, pandas_city_over_60 = pandas_aggregations(merged_orders)
    numpy_city_over_60, numpy_city_weather_matrix = numpy_vectorised_aggregations(
        merged_orders
    )
    agreement = compare_pandas_and_numpy(
        pandas_city_weather_summary,
        pandas_city_over_60,
        numpy_city_over_60,
        numpy_city_weather_matrix,
    )
    return PartAAnalysisResults(
        merged_orders=merged_orders,
        merge_verification=merge_verification,
        pandas_city_weather_summary=pandas_city_weather_summary,
        pandas_city_over_60=pandas_city_over_60,
        numpy_city_over_60=numpy_city_over_60,
        numpy_city_weather_matrix=numpy_city_weather_matrix,
        agreement=agreement,
    )


def calculate_log_skewness(train: pd.DataFrame) -> pd.DataFrame:
    """Calculate original and natural-log skewness for the two required fields.

    The natural logarithm is evaluated on a temporary Series only. It does not
    alter the source training DataFrame or any saved CSV file.
    """

    records: list[dict[str, float | str]] = []
    for column in ("delivery_time_min", "order_value_inr"):
        values = train[column]
        assert values.gt(0).all(), (
            f"{column} must be strictly positive before applying np.log."
        )
        records.append(
            {
                "feature": column,
                "original_skewness": float(values.skew()),
                "natural_log_skewness": float(pd.Series(np.log(values)).skew()),
            }
        )
    return pd.DataFrame(records)


def calculate_eta_correlations(train: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Rank eligible training-only Pearson correlations with delivery time.

    Ranking uses absolute correlation to identify strength, while the reported
    coefficient preserves its sign. Identifiers, targets, post-outcome fields and
    the derived outlier flag are documented but excluded from the feature ranking.
    """

    eligible_features = list(EDA_NUMERIC_FEATURES)
    missing_features = set(eligible_features).difference(train.columns)
    assert not missing_features, f"Training data is missing EDA columns: {missing_features}."
    assert train.loc[:, eligible_features].notna().all().all(), (
        "EDA correlation features must be imputed before correlation analysis."
    )

    coefficients = train.loc[:, eligible_features].corrwith(
        train["delivery_time_min"], method="pearson"
    )
    assert coefficients.notna().all(), "Pearson correlation calculation returned missing values."
    correlations = (
        coefficients.rename("pearson_correlation")
        .rename_axis("feature")
        .reset_index()
        .assign(absolute_correlation=lambda frame: frame["pearson_correlation"].abs())
        .sort_values("absolute_correlation", ascending=False, kind="stable")
        .reset_index(drop=True)
    )
    top_correlations = correlations.head(3).copy()

    considered_scope = pd.DataFrame(
        {
            "column": eligible_features,
            "status": "considered",
            "rationale": "Numeric order-time candidate evaluated descriptively.",
        }
    )
    excluded_scope = pd.DataFrame(
        [
            {"column": column, "status": "excluded", "rationale": rationale}
            for column, rationale in EDA_EXCLUDED_COLUMNS.items()
        ]
    )
    correlation_scope = pd.concat([considered_scope, excluded_scope], ignore_index=True)
    return top_correlations, correlation_scope


def _parse_raw_order_timestamps(raw_orders: pd.DataFrame) -> pd.Series:
    """Parse the two official raw timestamp formats without mixed-format guessing."""

    timestamp_text = raw_orders["order_ts"].astype("string").str.strip()
    year_first = timestamp_text.str.match(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}$", na=False)
    day_first = timestamp_text.str.match(r"^\d{2}/\d{2}/\d{4} \d{2}:\d{2}$", na=False)
    assert (year_first | day_first).all(), (
        "Raw order_ts contains a timestamp outside both expected formats."
    )
    parsed = pd.Series(pd.NaT, index=raw_orders.index, dtype="datetime64[ns]")
    parsed.loc[year_first] = pd.to_datetime(
        timestamp_text.loc[year_first], format="%Y-%m-%d %H:%M", errors="raise"
    )
    parsed.loc[day_first] = pd.to_datetime(
        timestamp_text.loc[day_first], format="%d/%m/%Y %H:%M", errors="raise"
    )
    return parsed


def assess_data_quality(
    raw_orders: pd.DataFrame, reference_date: pd.Timestamp
) -> pd.DataFrame:
    """Measure the four required quality dimensions without hardcoded counts.

    The assessment removes exact duplicate copies before counting accuracy,
    completeness and consistency defects. This makes each affected-row count
    reflect the unique record that the relevant later cleaning step receives and
    avoids counting the same duplicate data defect twice.
    """

    unique_raw = raw_orders.drop_duplicates(keep="first").copy()

    accuracy_mask = unique_raw["items"].eq(0) | (
        unique_raw["distance_km"].notna() & unique_raw["distance_km"].lt(0)
    )

    weather_text = unique_raw["weather"].astype("string").str.strip()
    completeness_mask = (
        unique_raw[["distance_km", "prep_time_min", "rider_load"]].isna().any(axis=1)
        | unique_raw["weather"].isna()
        | weather_text.eq("NA")
    )

    timestamp_text = unique_raw["order_ts"].astype("string").str.strip()
    day_first_dates = timestamp_text.str.match(r"^\d{2}/\d{2}/\d{4} \d{2}:\d{2}$", na=False)
    standardized_city = (
        unique_raw["city"]
        .astype("string")
        .str.strip()
        .str.title()
        .replace({"Bangalore": "Bengaluru"})
    )
    city_variants = unique_raw["city"].astype("string").ne(standardized_city)
    order_value_text = unique_raw["order_value_inr"].astype("string").str.strip()
    formatted_currency = order_value_text.str.contains(r"^INR\s|,", regex=True, na=False)
    consistency_mask = day_first_dates | city_variants | formatted_currency

    parsed_timestamps = _parse_raw_order_timestamps(unique_raw)
    official_start = pd.Timestamp("2026-01-01 00:00")
    official_end = pd.Timestamp("2026-04-30 23:59")
    outside_window = ~parsed_timestamps.between(official_start, official_end, inclusive="both")
    future_timestamp = parsed_timestamps.gt(reference_date)
    timeliness_mask = outside_window | future_timestamp

    return pd.DataFrame(
        [
            {
                "dimension": "Accuracy",
                "concrete_defect": "Zero-item orders or negative order distances.",
                "affected_rows": int(accuracy_mask.sum()),
                "relevant_cleaning_step": "Step 4: remove impossible values.",
                "remaining_limitations": "Valid extreme baskets are intentionally retained for Part C anomaly analysis.",
            },
            {
                "dimension": "Completeness",
                "concrete_defect": "Missing numeric operational values or weather recorded as text NA.",
                "affected_rows": int(completeness_mask.sum()),
                "relevant_cleaning_step": "Step 2 converts text NA to missing; Task 4 training-only imputation fills remaining missing values after the split.",
                "remaining_limitations": "Cleaning step 2 standardises missingness; it does not fill missing values.",
            },
            {
                "dimension": "Consistency",
                "concrete_defect": "Two timestamp formats, city spelling/case/space variants, or INR/comma value text.",
                "affected_rows": int(consistency_mask.sum()),
                "relevant_cleaning_step": "Step 2 standardises city text; Step 3 parses timestamps and converts currency text.",
                "remaining_limitations": "The cleaned fields are standardised; future source variants still need validation.",
            },
            {
                "dimension": "Timeliness",
                "concrete_defect": "Timestamp outside the official window or later than the reference date.",
                "affected_rows": int(timeliness_mask.sum()),
                "relevant_cleaning_step": "Task 3 validation asserts the official timestamp window; no correction is applied.",
                "remaining_limitations": f"Reference date checked: {reference_date.strftime('%Y-%m-%d')}; no violation is expected when the count is zero.",
            },
        ]
    )


def run_training_eda(
    train: pd.DataFrame, raw_orders: pd.DataFrame, reference_date: pd.Timestamp
) -> EDAResults:
    """Run Task 7 while isolating training EDA from raw-data quality measurement."""

    skewness = calculate_log_skewness(train)
    top_correlations, correlation_scope = calculate_eta_correlations(train)
    data_quality = assess_data_quality(raw_orders, reference_date)
    assert list(data_quality["dimension"]) == [
        "Accuracy",
        "Completeness",
        "Consistency",
        "Timeliness",
    ], "Data-quality report must contain exactly the four required dimensions."
    return EDAResults(
        skewness=skewness,
        top_correlations=top_correlations,
        correlation_scope=correlation_scope,
        data_quality=data_quality,
        timeliness_reference_date=reference_date,
    )
