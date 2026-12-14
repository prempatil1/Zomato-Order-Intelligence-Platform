"""Estimate internal ETA coverage offline from the original Part A training split.

The 10-minute operational tolerance and 100-row fallback cutoff are fixed in advance.
Part B already selected the Lasso on training data. These are approximate internal
estimates, not nested CV, calibrated individual probabilities or prediction intervals.
"""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import warnings

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Lasso
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline

from app.eta_confidence import (
    CV, ETA_SHA, MIN_GROUP, RESTAURANTS_SHA, TOLERANCE, TRAIN_ROWS, TRAIN_SHA,
    contract, csv_sha256, load_config,
)
from src.features import CATEGORICAL, INPUTS, NUMERIC, RESTAURANTS, make_feature_pipeline


def oof_predictions(x: pd.DataFrame, y: np.ndarray, production: Pipeline) -> np.ndarray:
    """Clone only the estimator. No saved fitted transformer participates in a fold."""
    estimator = production.named_steps["model"]
    counts = x["restaurant_id"].value_counts().to_dict()
    if (type(estimator) is not Lasso or list(x.columns) != INPUTS
            or production.named_steps["features"].kw_args != {"freq_counts": counts}):
        raise ValueError("Inconsistent production ETA feature or estimator contract")
    expected_names = production.named_steps["preprocess"].get_feature_names_out()
    predictions = np.full(len(x), np.nan)
    assigned = np.zeros(len(x), dtype=bool)
    for number, (fit, held) in enumerate(KFold(**CV).split(x), 1):
        if (len(fit) + len(held) != len(x) or np.intersect1d(fit, held).size
                or assigned[held].any() or np.union1d(fit, held).size != len(x)):
            raise ValueError(f"Invalid or repeated assignments in fold {number}")
        fitting = x.iloc[fit]
        frequencies = fitting["restaurant_id"].value_counts().to_dict()
        fold = make_feature_pipeline(frequencies, "linear")
        fold.steps.append(("model", clone(estimator)))
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            fold.fit(fitting, y[fit])
        prep, model = fold.named_steps["preprocess"], fold.named_steps["model"]
        if (list(prep.feature_names_in_) != NUMERIC + CATEGORICAL
                or not np.array_equal(prep.get_feature_names_out(), expected_names)
                or model.n_features_in_ != len(expected_names)
                or model.get_params(deep=False) != estimator.get_params(deep=False)):
            raise ValueError(f"Feature or Lasso contract mismatch in fold {number}")
        if (not np.isfinite(model.coef_).all() or not np.isfinite(model.intercept_)
                or not np.isfinite(model.dual_gap_)):
            raise ValueError(f"Invalid Lasso fit in fold {number}")
        values = fold.predict(x.iloc[held])
        if values.shape != held.shape or not np.isfinite(values).all():
            raise ValueError(f"Invalid held-out predictions in fold {number}")
        predictions[held] = values
        assigned[held] = True
        print(f"Fold {number} fit={len(fit)} held_out={len(held)}")
    if not assigned.all() or not np.isfinite(predictions).all():
        raise ValueError("Incomplete ETA out-of-fold coverage")
    return predictions


def summarize(errors: np.ndarray) -> dict:
    """Count the inclusive boundary using unrounded residuals in minutes."""
    n = len(errors)
    hits = int(np.count_nonzero(np.abs(errors) <= TOLERANCE))
    return {"count": n, "covered": hits, "coverage": hits / n if n else None,
            "rmse_minutes": float(np.sqrt(np.mean(np.square(errors)))) if n else None}


def publish(path: Path, data: dict, version: str, params: dict) -> None:
    """Validate staged bytes and publish without replacing an existing review candidate."""
    with TemporaryDirectory(dir=path.parent) as temp:
        staged = Path(temp) / path.name
        staged.write_text(json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n",
                          encoding="utf-8", newline="\n")
        if load_config(staged, version, params) != data:
            raise ValueError("Staged ETA confidence read-back differs")
        try:
            # Same-volume, atomic create-if-absent. Never replace a concurrent publication.
            if os.name == "nt":
                staged.rename(path)
            else:
                os.link(staged, path)
        except FileExistsError:
            if load_config(path, version, params) != data:
                raise ValueError("Existing ETA confidence differs. Review before replacing it.") from None
            print(f"Unchanged artifact preserved: {path}")
        else:
            print(f"Published {path}")


def main() -> None:
    # Reuse the API's SHA-256-before-joblib loader and exact validation rules.
    # Importing the app does not enter its lifespan or require an existing config.
    from app.main import Checkout, MODELS, ROOT, load_predictor

    training = ROOT / "data/train.csv"
    if csv_sha256(training) != TRAIN_SHA or csv_sha256(RESTAURANTS) != RESTAURANTS_SHA:
        raise ValueError("Expected the original training and restaurant CSV fingerprints")
    eta = load_predictor("eta", ETA_SHA, "Lasso")
    params = eta.pipeline.named_steps["model"].get_params(deep=False)
    rows = pd.read_csv(training, usecols=[*INPUTS, "delivery_time_min", "order_id"],
                       skip_blank_lines=False)
    x = rows[INPUTS]
    y = rows["delivery_time_min"].to_numpy(dtype=float)
    if (len(rows) != TRAIN_ROWS or rows["order_id"].isna().any()
            or not rows["order_id"].is_unique or not np.isfinite(y).all()):
        raise ValueError("Expected 9,568 distinct training orders with finite ETA targets")
    if list(Checkout.model_fields) != INPUTS:
        raise ValueError("Checkout and Part B input contracts differ")
    eligible = x["weather"].notna().to_numpy()
    missing = x[["distance_km", "rider_load"]].isna().any(axis=1).to_numpy()
    # Missing weather is the only permitted exclusion. Reject any other API mismatch.
    checkout = x.loc[eligible].astype(object)
    for record in checkout.where(checkout.notna(), None).to_dict("records"):
        Checkout.model_validate(record)

    errors = oof_predictions(x, y, eta.pipeline) - y
    if csv_sha256(training) != TRAIN_SHA or csv_sha256(RESTAURANTS) != RESTAURANTS_SHA:
        raise ValueError("Reference CSV changed during estimation")
    excluded = int((~eligible).sum())
    groups = {"overall": summarize(errors[eligible]),
              "complete": summarize(errors[eligible & ~missing]),
              "missing": summarize(errors[eligible & missing])}
    data = {"contract": contract(eta.version, params), "excluded_missing_weather": excluded,
            "groups": groups}
    print(f"OOF predictions={len(errors)}. Missing weather excluded only from aggregation={excluded}")
    print(f"Absolute error <= {TOLERANCE} minutes. Below {MIN_GROUP} rows use overall coverage.")
    for key, group in groups.items():
        source = key if group["count"] >= MIN_GROUP else "overall"
        print(key, group, "serving source =", source)
    print("Training-selected Lasso. Approximate internal coverage only, without nested CV, "
          "individual calibration or guaranteed prediction intervals.")
    publish(MODELS / "eta_confidence.json", data, eta.version, params)


if __name__ == "__main__":
    main()
