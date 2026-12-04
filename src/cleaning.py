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
NUMERIC_IMPUTATION_COLUMNS: Sequence[str] = (
    "distance_km",
    "prep_time_min",
    "rider_load",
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


def flag_outliers(
    train: pd.DataFrame, test: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float | int]]:
    """Add a training-derived IQR outlier flag to train and test orders.

    Q1, Q3 and the IQR fences are learned from the training ``order_value_inr``
    values only. The resulting ``is_value_outlier`` column is an integer binary
    flag; it never removes rows or changes an order's basket value.

    Args:
        train: Training orders before outlier flagging.
        test: Held-out test orders before outlier flagging.

    Returns:
        Flagged copies of training and test data plus the training-derived
        quartiles, fences, per-subset flag counts and missing-cell counts needed
        for the Part A audit report.
    """

    flagged_train = train.copy(deep=True)
    flagged_test = test.copy(deep=True)

    q1 = float(flagged_train["order_value_inr"].quantile(0.25))
    q3 = float(flagged_train["order_value_inr"].quantile(0.75))
    iqr = q3 - q1
    lower_fence = q1 - 1.5 * iqr
    upper_fence = q3 + 1.5 * iqr

    for orders in (flagged_train, flagged_test):
        is_outlier = orders["order_value_inr"].lt(lower_fence) | orders[
            "order_value_inr"
        ].gt(upper_fence)
        orders["is_value_outlier"] = is_outlier.fillna(False).astype(int)

    audit_info: dict[str, float | int] = {
        "q1": q1,
        "q3": q3,
        "iqr": iqr,
        "lower_fence": lower_fence,
        "upper_fence": upper_fence,
        "train_outlier_count": int(flagged_train["is_value_outlier"].sum()),
        "test_outlier_count": int(flagged_test["is_value_outlier"].sum()),
        "train_missing_cells": _missing_cell_count(flagged_train),
        "test_missing_cells": _missing_cell_count(flagged_test),
    }
    return flagged_train, flagged_test, audit_info


def _assert_imputation_preserves_existing_values(
    original: pd.DataFrame, imputed: pd.DataFrame, subset_name: str
) -> None:
    """Assert that only cells originally missing were changed by imputation."""

    assert len(imputed) == len(original), (
        f"Imputation changed the {subset_name} row count."
    )
    assert imputed["order_id"].equals(original["order_id"]), (
        f"Imputation changed or reordered {subset_name} order IDs."
    )
    for target_column in ("delivery_time_min", "cancelled"):
        assert imputed[target_column].equals(original[target_column]), (
            f"Imputation changed {subset_name} target column {target_column}."
        )
    assert imputed["is_value_outlier"].equals(original["is_value_outlier"]), (
        f"Imputation changed {subset_name} outlier flags."
    )

    for column in original.columns:
        originally_present = original[column].notna()
        assert imputed.loc[originally_present, column].equals(
            original.loc[originally_present, column]
        ), f"Imputation changed non-missing {subset_name} values in {column}."


def impute_train_test(
    train: pd.DataFrame, test: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float | int | str]]:
    """Impute missing values with statistics learned from training data only.

    Numeric medians for ``distance_km``, ``prep_time_min`` and ``rider_load``,
    plus the modal ``weather`` value, are calculated from ``train`` and applied
    unchanged to both returned copies. Assertions protect row identity, targets,
    outlier flags and every originally non-missing value.

    Args:
        train: Flagged training orders.
        test: Flagged held-out test orders.

    Returns:
        Imputed copies of training and test data and an audit dictionary holding
        training-derived imputation values and before/after missing-cell totals.
    """

    imputed_train = train.copy(deep=True)
    imputed_test = test.copy(deep=True)

    numeric_medians = train.loc[:, list(NUMERIC_IMPUTATION_COLUMNS)].median()
    weather_modes = train["weather"].mode(dropna=True)
    assert not weather_modes.empty, "Training weather has no non-missing mode to impute."
    weather_mode = str(weather_modes.iloc[0])

    train_missing_before = _missing_cell_count(imputed_train)
    test_missing_before = _missing_cell_count(imputed_test)
    for column in NUMERIC_IMPUTATION_COLUMNS:
        imputed_train[column] = imputed_train[column].fillna(numeric_medians[column])
        imputed_test[column] = imputed_test[column].fillna(numeric_medians[column])
    imputed_train["weather"] = imputed_train["weather"].fillna(weather_mode)
    imputed_test["weather"] = imputed_test["weather"].fillna(weather_mode)

    assert not imputed_train.isna().any().any(), (
        "Training data still contains missing values after imputation."
    )
    assert not imputed_test.isna().any().any(), (
        "Test data still contains missing values after imputation."
    )
    _assert_imputation_preserves_existing_values(train, imputed_train, "training")
    _assert_imputation_preserves_existing_values(test, imputed_test, "test")

    audit_info: dict[str, float | int | str] = {
        "distance_km_median": float(numeric_medians["distance_km"]),
        "prep_time_min_median": float(numeric_medians["prep_time_min"]),
        "rider_load_median": float(numeric_medians["rider_load"]),
        "weather_mode": weather_mode,
        "train_missing_cells_before": train_missing_before,
        "test_missing_cells_before": test_missing_before,
        "train_missing_cells_after": _missing_cell_count(imputed_train),
        "test_missing_cells_after": _missing_cell_count(imputed_test),
    }
    return imputed_train, imputed_test, audit_info
