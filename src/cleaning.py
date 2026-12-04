"""Reusable cleaning and validation helpers for the raw orders dataset.

The functions in this module intentionally cover only Part A cleaning steps 1–4.
They do not split data, calculate outlier fences, impute values, or create model
features; those later tasks must learn their statistics from training data only.
"""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd
from pandas.api.types import is_datetime64_any_dtype, is_numeric_dtype


MISSING_VALUE_COLUMNS: Sequence[str] = (
    "distance_km",
    "prep_time_min",
    "rider_load",
    "weather",
)
EXPECTED_CITIES = {"Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"}
ORDER_TS_START = pd.Timestamp("2026-01-01 00:00")
ORDER_TS_END = pd.Timestamp("2026-04-30 23:59")


def _missing_cell_count(df: pd.DataFrame) -> int:
    """Return missing cells across the four fields audited in Part A."""

    return int(df.loc[:, list(MISSING_VALUE_COLUMNS)].isna().sum().sum())


def _audit_record(stage: str, df: pd.DataFrame) -> dict[str, int | str]:
    """Build one structured audit record from the current cleaning state."""

    return {
        "stage": stage,
        "row_count": int(len(df)),
        "missing_cells": _missing_cell_count(df),
    }


def clean_orders(df: pd.DataFrame) -> tuple[pd.DataFrame, list[dict[str, int | str]]]:
    """Clean raw orders without mutating the caller's DataFrame.

    The four required steps run in order: remove exact duplicate rows, standardise
    strings, correct value/timestamp types, and remove impossible item or distance
    values. Valid extreme baskets are deliberately retained for Part C.

    Args:
        df: Raw orders loaded with the Part A-required pandas options.

    Returns:
        A tuple containing a new cleaned DataFrame and an ordered list of audit
        dictionaries. Each dictionary has ``stage``, ``row_count`` and
        ``missing_cells``; the latter is the total over ``distance_km``,
        ``prep_time_min``, ``rider_load`` and ``weather``.
    """

    orders = df.copy(deep=True)
    audit_records = [_audit_record("Before cleaning", orders)]

    # Step 1: remove only rows that are identical in every column.
    orders = orders.drop_duplicates(keep="first").copy()
    audit_records.append(_audit_record("After step 1: remove exact duplicates", orders))

    # Step 2: clean text fields before interpreting their values.
    orders["city"] = orders["city"].astype("string").str.strip().str.title()
    orders["city"] = orders["city"].replace({"Bangalore": "Bengaluru"})
    orders["weather"] = orders["weather"].astype("string").str.strip()
    orders["weather"] = orders["weather"].mask(orders["weather"].eq("NA"), pd.NA)
    orders["payment_mode"] = orders["payment_mode"].astype("string").str.strip()
    orders["order_ts"] = orders["order_ts"].astype("string").str.strip()
    orders["order_value_inr"] = orders["order_value_inr"].astype("string").str.strip()
    audit_records.append(_audit_record("After step 2: standardise strings", orders))

    # Step 3: use an explicit parser for each known timestamp representation.
    cleaned_value = (
        orders["order_value_inr"]
        .str.replace("INR", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
    )
    orders["order_value_inr"] = pd.to_numeric(cleaned_value, errors="raise").astype(float)

    timestamp_text = orders["order_ts"]
    year_first = timestamp_text.str.match(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}$", na=False)
    parsed_timestamps = pd.Series(pd.NaT, index=orders.index, dtype="datetime64[ns]")
    parsed_timestamps.loc[year_first] = pd.to_datetime(
        timestamp_text.loc[year_first],
        format="%Y-%m-%d %H:%M",
        errors="raise",
    )
    parsed_timestamps.loc[~year_first] = pd.to_datetime(
        timestamp_text.loc[~year_first],
        format="%d/%m/%Y %H:%M",
        errors="raise",
    )
    orders["order_ts"] = parsed_timestamps
    audit_records.append(_audit_record("After step 3: correct types", orders))

    # Step 4: retain missing distances but remove explicitly impossible observations.
    valid_items = orders["items"].ne(0)
    valid_distance = orders["distance_km"].isna() | orders["distance_km"].ge(0)
    orders = orders.loc[valid_items & valid_distance].copy()
    audit_records.append(_audit_record("After step 4: remove impossible values", orders))

    return orders, audit_records


def validate_clean_orders(df: pd.DataFrame) -> None:
    """Assert the required post-cleaning data-quality conditions.

    The function returns ``None`` when every assertion passes and raises an
    ``AssertionError`` with a descriptive message for the first failed condition.
    """

    assert not df.duplicated().any(), "Cleaned orders still contain exact duplicate rows."
    assert df["city"].notna().all(), "Cleaned orders contain a missing city."
    assert set(df["city"].unique()) == EXPECTED_CITIES, (
        "Cleaned cities must be exactly Bengaluru, Mumbai, Delhi, Hyderabad and Pune."
    )
    assert df["items"].notna().all(), "Cleaned orders contain a missing items value."
    assert df["items"].ge(1).all(), "Every cleaned items value must be at least 1."

    non_missing_distance = df.loc[df["distance_km"].notna(), "distance_km"]
    assert non_missing_distance.gt(0).all(), (
        "Every non-missing cleaned distance_km value must be positive."
    )

    assert is_datetime64_any_dtype(df["order_ts"]), (
        "Cleaned order_ts must use a pandas datetime dtype."
    )
    assert df["order_ts"].notna().all(), "Every cleaned order_ts value must parse successfully."
    assert df["order_ts"].between(ORDER_TS_START, ORDER_TS_END, inclusive="both").all(), (
        "Every cleaned order_ts must be between 2026-01-01 00:00 and 2026-04-30 23:59."
    )
    assert is_numeric_dtype(df["order_value_inr"]), (
        "Cleaned order_value_inr must be numeric."
    )
