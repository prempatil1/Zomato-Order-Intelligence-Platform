"""Checkout-time ETA features and reusable estimator pipeline prefixes."""

from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler


RESTAURANTS = Path(__file__).resolve().parents[1] / "data" / "restaurants.csv"
INPUTS = [
    "restaurant_id", "order_ts", "city", "items", "order_value_inr",
    "distance_km", "rider_load", "weather", "payment_mode", "promo_used",
]
ATTRIBUTES = ["cuisine", "rating", "avg_prep_min", "price_tier"]
NUMERIC = [
    "items", "order_value_inr", "distance_km", "rider_load", "promo_used",
    "rating", "avg_prep_min", "price_tier", "hour", "peak_hour", "hour_sin",
    "hour_cos", "restaurant_frequency", "distance_rain_interaction",
]
CATEGORICAL = ["city", "weather", "payment_mode", "cuisine", "distance_band"]


def build_features(df: pd.DataFrame, freq_counts: dict) -> pd.DataFrame:
    """Construct checkout features in input order, retaining missing observations.

    The interaction equals distance times a rain/heavy-rain indicator. Distance
    bands have right-inclusive upper bounds of 3 and 6 km.
    """
    restaurants = pd.read_csv(RESTAURANTS, usecols=["restaurant_id", *ATTRIBUTES])
    features = df.loc[:, INPUTS].merge(
        restaurants, on="restaurant_id", how="left", validate="many_to_one", sort=False
    )
    features.index = df.index
    hour = pd.to_datetime(features["order_ts"], errors="raise").dt.hour
    features["hour"] = hour
    features["peak_hour"] = hour.between(19, 21).astype(float).where(hour.notna())
    angle = 2 * np.pi * hour / 24
    features["hour_sin"] = np.sin(angle)
    features["hour_cos"] = np.cos(angle)
    features["restaurant_frequency"] = features["restaurant_id"].map(freq_counts).fillna(0)
    weather = features["weather"]
    rain = weather.isin(["rain", "heavy_rain"]).astype(float).where(weather.notna())
    distance = features["distance_km"]
    features["distance_rain_interaction"] = distance * rain
    features["distance_band"] = pd.cut(
        distance, [-np.inf, 3, 6, np.inf], labels=["short", "medium", "long"]
    )
    # Give the categorical imputer ordinary strings and a consistent NaN sentinel.
    for name in CATEGORICAL:
        values = features[name].astype(object)
        features[name] = values.where(values.notna(), np.nan)
    return features[NUMERIC + CATEGORICAL]


def make_feature_pipeline(freq_counts: dict, family: Literal["linear", "tree"]) -> Pipeline:
    """Build an unfitted preprocessing prefix to which an estimator can be appended."""
    if family not in ("linear", "tree"):
        raise ValueError("Expected a linear or tree preprocessing configuration.")
    numeric_steps = [("impute", SimpleImputer(strategy="median"))]
    if family == "linear":
        numeric_steps.append(("scale", StandardScaler()))
    categories = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(drop="first" if family == "linear" else None,
                                 handle_unknown="ignore")),
    ])
    preprocess = ColumnTransformer([
        ("numeric", Pipeline(numeric_steps), NUMERIC),
        ("categorical", categories, CATEGORICAL),
    ], remainder="drop")
    return Pipeline([
        ("features", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})),
        ("preprocess", preprocess),
    ])
