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
