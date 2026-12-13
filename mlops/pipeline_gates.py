"""Evaluate the frozen Part B release candidate from the repository root."""

import argparse
import hashlib
import io
import json
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import Lasso, LogisticRegression
from sklearn.metrics import average_precision_score, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from src.features import CATEGORICAL, INPUTS, NUMERIC, build_features


ETA_HASH = "82b5427f29130cbc1fc97915feee12521205b31d370a6bf84e8a6f9b01f91189"
CANCEL_HASH = "0b4a4445dfe94e27bb50b44240e03bd8756aa55a12261c8e89d150dfff8c6ab0"
ETA_TARGET = "delivery_time_min"
DEFAULT_SHARE = 0.05
RAW = [
    "restaurant_id", "order_ts", "city", "items", "order_value_inr",
    "distance_km", "rider_load", "weather", "payment_mode", "promo_used",
]
ENGINEERED = NUMERIC + CATEGORICAL
# Part B linear pipelines drop the first level of each categorical feature.
ENCODED = [
    "city_Delhi", "city_Hyderabad", "city_Mumbai", "city_Pune",
    "weather_heavy_rain", "weather_rain", "payment_mode_cod", "payment_mode_upi",
    "payment_mode_wallet", "cuisine_Chinese", "cuisine_Desserts", "cuisine_North Indian",
    "cuisine_Pizza", "cuisine_South Indian", "distance_band_medium", "distance_band_short",
]
TRANSFORMED = [f"numeric__{n}" for n in NUMERIC] + [f"categorical__{n}" for n in ENCODED]
DATA, MODEL, OUTPUT = "Data quality", "Model performance", "Prediction outputs"


@dataclass
class GateResult:
    """Each decision retains the individual checks and their measured reasons."""

    name: str
    checks: list[tuple[bool, str]] = field(default_factory=list)

    def check(self, condition: bool, reason: str) -> None:
        self.checks.append((bool(condition), reason))

    @property
    def passed(self) -> bool:
        return bool(self.checks) and all(ok for ok, _ in self.checks)


def print_result(result: GateResult) -> None:
    print(f"\n{result.name}: {'PASS' if result.passed else 'FAIL'}")
    for ok, reason in result.checks:
        print(f"  {'PASS' if ok else 'FAIL'} | {reason}")


def load_pipeline(name: str, digest: str, estimator: type) -> Pipeline:
    """Deserialize only the exact bytes authenticated against the Part B checkpoint."""
    path = Path("models") / f"{name}_pipeline.joblib"
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != digest:
        raise ValueError(f"{path} SHA-256 mismatch, refusing to deserialize")
    pipeline = joblib.load(io.BytesIO(content))
    if list(pipeline.named_steps) != ["features", "preprocess", "model"]:
        raise ValueError(f"{path} has unexpected pipeline steps")
    first = pipeline["features"]
    if not isinstance(first, FunctionTransformer) or first.func is not build_features:
        raise ValueError(f"{path} must start with FunctionTransformer(build_features)")
    counts = first.kw_args["freq_counts"]
    if not isinstance(counts, dict) or len(counts) != 240 or sum(counts.values()) != 9568:
        raise ValueError(f"{path} requires embedded counts for 240 restaurants and 9568 orders")
    if not isinstance(pipeline["model"], estimator):
        raise ValueError(f"{path} requires the saved {estimator.__name__}")
    return pipeline


def load_candidate() -> tuple[Pipeline, Pipeline, int, float]:
    eta = load_pipeline("eta", ETA_HASH, Lasso)
    cancel = load_pipeline("cancel", CANCEL_HASH, LogisticRegression)
    if eta["features"].kw_args["freq_counts"] != cancel["features"].kw_args["freq_counts"]:
        raise ValueError("Embedded training frequencies disagree")
    contract = json.loads(Path("models/cancel_threshold.json").read_bytes())
    classes = cancel.classes_.tolist()
    positive = contract["positive_class"]
    if (contract["model"] != "Default logistic" or contract["threshold"] != 0.13
            or contract["decision_rule"] != "probability >= threshold"
            or type(positive) is not int or positive != 1 or sorted(classes) != [0, 1]):
        raise ValueError("Expected Default logistic, classes 0/1 and P(class 1) >= 0.13")
    return eta, cancel, classes.index(positive), contract["threshold"]


def binary_target(target: pd.Series) -> bool:
    return bool(target.isin([0, 1]).all() and target.nunique() == 2)


def valid_share(value: float) -> bool:
    return 0 < value <= 0.5


def check_split(result: GateResult, frame: pd.DataFrame, split: str,
                expected_counts: tuple[int, int]) -> None:
    """Check observed targets and reconcile class counts with the original split."""
    missing = sorted(set([*RAW, "cancelled", ETA_TARGET]) - set(frame.columns))
    result.check(not missing, f"{split} rows={len(frame)}, missing required columns={missing}")
    if missing:
        return
    target = frame["cancelled"]
    result.check(binary_target(target),
                 f"{split} cancelled requires both 0 and 1, missing={target.isna().sum()}, "
                 f"outside domain={sum(~target.dropna().isin([0, 1]))}")
    counts = (int(target.eq(0).sum()), int(target.eq(1).sum()))
    result.check(counts == expected_counts and len(frame) == sum(expected_counts),
                 f"{split} class 0={counts[0]}, class 1={counts[1]}, expected={expected_counts}")
    delivery = pd.to_numeric(frame[ETA_TARGET], errors="coerce").to_numpy(dtype=float)
    invalid = int((~np.isfinite(delivery) | (delivery <= 0)).sum())
    result.check(invalid == 0, f"{split} missing, non-finite or non-positive ETA targets={invalid}")


def check_share(result: GateResult, target: pd.Series, minimum: float) -> None:
    minority = min(int(target.eq(0).sum()), int(target.eq(1).sum()))
    share = minority / len(target) if len(target) else 0.0
    result.check(valid_share(minimum) and share >= minimum,
                 f"minority count={minority}, share={share:.8%}, required >= {minimum:.8%} "
                 "(minimum must be in (0, 0.5])")


def check_variation(result: GateResult, frame: pd.DataFrame, space: str) -> None:
    # Missing values do not create a second distinct observed value.
    distinct = frame.nunique(dropna=True)
    constant = distinct[distinct <= 1].index.tolist()
    result.check(not constant, f"{space} constant or entirely missing features={constant}")


def check_matrix(result: GateResult, name: str, matrix, rows: int,
                 names: list[str], estimator_width: int) -> None:
    """Inspect every value, including implicit sparse zeros in this small 9568 x 30 matrix."""
    values = matrix.toarray() if sparse.issparse(matrix) else np.asarray(matrix)
    shape_ok = values.shape == (rows, 30)
    result.check(shape_ok and estimator_width == 30,
                 f"{name} transformed shape={values.shape}, expected=({rows}, 30), "
                 f"estimator inputs={estimator_width}, expected=30")
    result.check(names == TRANSFORMED, f"{name} transformed names in Part B order"
                 + ("" if names == TRANSFORMED else f", observed={names}"))
    missing = int(pd.isna(values).sum())
    nonfinite = int((~np.isfinite(values)).sum())
    result.check(missing == 0 and nonfinite == 0,
                 f"{name} after preprocessing missing={missing}, non-finite={nonfinite}")
    if values.ndim == 2 and len(names) == values.shape[1]:
        check_variation(result, pd.DataFrame(values, columns=names), f"{name} transformed")


def data_quality_gate(train: pd.DataFrame, eta: Pipeline, cancel: Pipeline,
                      minimum: float = DEFAULT_SHARE) -> GateResult:
    result = GateResult(DATA)
    check_split(result, train, "train", (8942, 626))
    if "cancelled" in train:
        check_share(result, train["cancelled"], minimum)
    if not set(RAW).issubset(train.columns):
        return result
    raw = train[RAW]
    result.check(INPUTS == RAW and raw.shape[1] == 10,
                 f"raw inputs={raw.shape[1]}, expected=10 in checkout order, source={INPUTS}")
    check_variation(result, raw, "raw")
    for name, pipeline in [("ETA", eta), ("Cancellation", cancel)]:
        try:
            features = pipeline["features"].transform(raw)
            prep = pipeline["preprocess"]
            ordered = list(features.columns) == list(prep.feature_names_in_) == ENGINEERED
            result.check(ordered and features.shape == (len(train), 19),
                         f"{name} engineered columns={features.shape[1]}, expected=19, "
                         f"fitted name order matches={ordered}")
            check_variation(result, features, f"{name} engineered")
            matrix = prep.transform(features)
            check_matrix(result, name, matrix, len(train), list(prep.get_feature_names_out()),
                         pipeline["model"].n_features_in_)
        except Exception as exc:
            result.check(False, f"{name} preprocessing failed: {type(exc).__name__}: {exc}")
    return result


def check_probabilities(result: GateResult, scores: np.ndarray, rows: int) -> bool:
    nan = int(np.isnan(scores).sum())
    infinite = int(np.isinf(scores).sum())
    outside = int(((scores < 0) | (scores > 1)).sum())
    valid = rows > 0 and scores.shape == (rows,) and not (nan or infinite or outside)
    result.check(valid, f"P(cancelled=1) shape={scores.shape}, expected=({rows},), "
                 f"NaN={nan}, infinite={infinite}, outside [0, 1]={outside}")
    return valid


def check_rmse(result: GateResult, baseline: float, actual: float) -> None:
    if not np.isfinite(baseline) or baseline <= 0:
        result.check(False, f"Cannot calculate improvement with baseline RMSE={baseline}")
        return
    maximum = 0.70 * baseline
    improvement = (baseline - actual) / baseline
    result.check(np.isfinite(actual) and 0 <= actual <= maximum,
                 f"ETA test RMSE (minutes): baseline={baseline:.10f}, model={actual:.10f}, "
                 f"maximum={maximum:.10f}, improvement={improvement:.8%}, required >= 30%")


def check_ap(result: GateResult, ap: float, rate: float) -> None:
    result.check(np.isfinite(ap) and 2 * rate <= ap <= 1,
                 f"PR-AUC (average_precision_score)={ap:.10f}, minimum=2 x {rate:.10f} "
                 f"= {2 * rate:.10f}")


def reconcile_eta(result: GateResult, baseline: float, actual: float) -> None:
    """Use displayed precision only for matching the published Part B tables."""
    result.check(f"{baseline:.6f}" == "14.749624" and f"{actual:.9f}" == "5.576768139",
                 "Part B ETA report expects baseline 14.749624 and Lasso 5.576768139")
    log = pd.read_csv("experiments/experiment_log.csv", float_precision="round_trip")
    final = log.loc[log["run_id"] == "FINAL"]
    if len(final) != 1 or final.iloc[0]["model"] != "Lasso":
        result.check(False, "Expected one FINAL row for Lasso in the experiment log")
        return
    recorded = float(final.iloc[0]["test_rmse"])
    result.check(np.isclose(actual, recorded, rtol=0, atol=1e-10),
                 f"FINAL Lasso RMSE={recorded:.15g}, observed={actual:.15g}, tolerance=1e-10")


def model_gate(train: pd.DataFrame, test: pd.DataFrame, predictions: np.ndarray,
               scores: np.ndarray) -> GateResult:
    """Evaluate one frozen prediction batch against the original held-out targets."""
    result = GateResult(MODEL)
    check_split(result, test, "test", (2235, 157))
    targets_ok = result.passed
    scores_ok = check_probabilities(result, scores, len(test))
    if not targets_ok:
        result.check(False, "Cannot evaluate RMSE or AP with an invalid test split")
        return result

    if predictions.shape == (len(test),) and np.isfinite(predictions).all():
        mean = float(train[ETA_TARGET].mean())
        observed = test[ETA_TARGET].to_numpy(dtype=float)
        baseline = float(np.sqrt(np.mean((observed - mean) ** 2)))
        actual = float(root_mean_squared_error(observed, predictions))
        check_rmse(result, baseline, actual)
        reconcile_eta(result, baseline, actual)
    else:
        result.check(False, "RMSE unavailable: expected one finite ETA per test order")

    if scores_ok:
        labels = test["cancelled"]
        positives = int(labels.eq(1).sum())
        rate = positives / len(test)
        ap = float(average_precision_score(labels, scores, pos_label=1))
        check_ap(result, ap, rate)
        result.check(f"{ap:.8f}" == "0.33446011",
                     f"test positives={positives}/{len(test)}, rate={rate:.10f}, "
                     "Part B cancellation report expects held-out AP 0.33446011")
    else:
        result.check(False, "AP unavailable: invalid positive-class probabilities")
    return result


def output_gate(predictions: np.ndarray, scores: np.ndarray, flags: np.ndarray,
                threshold: float, rows: int) -> GateResult:
    """Validate the actual flags separately from the scores used to derive them."""
    result = GateResult(OUTPUT)
    finite = np.isfinite(predictions)
    nonpositive = int((predictions <= 0).sum())
    bounds = (f"min={predictions.min():.8f}, max={predictions.max():.8f}"
              if predictions.size else "min/max unavailable")
    result.check(rows > 0 and predictions.shape == (rows,) and finite.all() and not nonpositive,
                 f"ETA count={predictions.size}, shape={predictions.shape}, expected=({rows},), "
                 f"{bounds}, non-positive={nonpositive}, non-finite={(~finite).sum()}")
    zeros, ones = int((flags == 0).sum()), int((flags == 1).sum())
    unexpected = flags.size - zeros - ones
    integer = np.issubdtype(flags.dtype, np.integer)
    result.check(flags.shape == (rows,) and integer and unexpected == 0,
                 f"flags shape={flags.shape}, expected=({rows},), integer={integer}, "
                 f"class 0={zeros}, class 1={ones}, unexpected={unexpected}")
    result.check(threshold == 0.13 and scores.shape == (rows,) and np.isfinite(scores).all()
                 and ((scores >= 0) & (scores <= 1)).all()
                 and np.array_equal(flags, scores >= threshold),
                 f"flags must equal valid P(cancelled=1) >= saved threshold {threshold}")
    return result


def run_release(minimum: float, simulate: bool) -> int:
    """Fail closed on missing prerequisites and identify any unevaluated gates."""
    pending = [DATA, MODEL, OUTPUT]
    try:
        train = pd.read_csv("data/train.csv", skip_blank_lines=False)
        eta, cancel, positive_index, threshold = load_candidate()
        print("Trusted Lasso and LogisticRegression loaded, matching embedded counts "
              "for 240 restaurants and 9568 orders")
        candidate = train
        if simulate:
            candidate = train.copy(deep=True)
            candidate["items"] = 1
            print("DELIBERATE FAILURE: set items=1 throughout an in-memory training copy")
        quality = data_quality_gate(candidate, eta, cancel, minimum)
        print_result(quality)
        pending.pop(0)
        if not quality.passed:
            print("Model performance and Prediction outputs: SKIPPED because data quality failed")
            print("Release: BLOCKED")
            return 1

        test = pd.read_csv("data/test.csv", skip_blank_lines=False)
        inputs = test[RAW]
        predictions = np.asarray(eta.predict(inputs), dtype=float)
        probabilities = np.asarray(cancel.predict_proba(inputs), dtype=float)
        if probabilities.shape != (len(test), 2):
            raise ValueError(f"predict_proba shape={probabilities.shape}, expected ({len(test)}, 2)")
        scores = probabilities[:, positive_index]
        performance = model_gate(train, test, predictions, scores)
        print_result(performance)
        pending.pop(0)
        if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
            print("Prediction outputs: SKIPPED because probabilities cannot define valid flags")
            print("Release: BLOCKED")
            return 1
        flags = (scores >= threshold).astype(int)
        outputs = output_gate(predictions, scores, flags, threshold, len(test))
        print_result(outputs)
        passed = performance.passed and outputs.passed
        print(f"Release: {'PASS' if passed else 'BLOCKED'}")
        return 0 if passed else 1
    except Exception as exc:
        print(f"{pending[0]}: FAIL | {type(exc).__name__}: {exc}")
        for name in pending[1:]:
            print(f"{name}: SKIPPED because {pending[0]} could not finish")
        print("Release: BLOCKED")
        return 2


def check_only() -> int:
    """Exercise gate boundaries on fixtures without reading any release resources."""
    checks = GateResult("Model-free checks only (no release decision)")

    def expect(name, expected, function, *args):
        fixture = GateResult(name)
        function(fixture, *args)
        checks.check(bool(fixture.checks) and fixture.passed == expected, name)

    checks.check(binary_target(pd.Series([0, 1])), "binary target")
    checks.check(not binary_target(pd.Series([0, 2, 1])), "reject third class")
    checks.check(not binary_target(pd.Series([0, 1, np.nan])), "reject missing label")
    checks.check(not binary_target(pd.Series([0, 0])), "reject absent positive class")
    expect("missing target column", False, check_split,
           pd.DataFrame(columns=[*RAW, ETA_TARGET]), "fixture", (0, 0))
    expect("below 5%", False, check_share, pd.Series([0] * 20 + [1]), 0.05)
    expect("exactly 5%", True, check_share, pd.Series([0] * 19 + [1]), 0.05)
    expect("constant raw", False, check_variation, pd.DataFrame({"items": [1, 1]}), "raw")
    expect("entirely missing", False, check_variation,
           pd.DataFrame({"city": [None, None]}), "raw")

    matrix = np.vstack([np.zeros(30), np.ones(30), np.full(30, 2.0)])
    expect("valid sparse", True, check_matrix, "test", sparse.csr_matrix(matrix),
           3, TRANSFORMED, 30)
    expect("wrong width", False, check_matrix, "test", matrix[:, :-1], 3, TRANSFORMED, 30)
    for value in (np.nan, np.inf):
        changed = matrix.copy()
        changed[0, 0] = value
        expect(f"transformed {value}", False, check_matrix, "test", changed, 3, TRANSFORMED, 30)
    matrix[:, 0] = 0
    expect("constant sparse column", False, check_matrix, "test", sparse.csr_matrix(matrix),
           3, TRANSFORMED, 30)

    expect("exactly 30% improvement", True, check_rmse, 10, 7)
    expect("insufficient improvement", False, check_rmse, 10, 7.01)
    expect("zero baseline", False, check_rmse, 0, 1)
    expect("exactly twice prevalence", True, check_ap, 0.2, 0.1)
    expect("insufficient AP", False, check_ap, 0.19, 0.1)
    for value in (np.nan, np.inf, -np.inf, -0.01, 1.01):
        expect(f"invalid score {value}", False, check_probabilities, np.array([value]), 1)
    expect("wrong score shape", False, check_probabilities, np.array([[0.3]]), 1)

    scores = np.array([0.12, 0.13])
    flags = np.array([0, 1])
    eta = np.array([10.0, 12.0])
    checks.check(output_gate(eta, scores, flags, 0.13, 2).passed, "inclusive threshold")
    for bad in ([0, 2], [0, 0], [0, np.nan], [0.0, 1.0], [0]):
        checks.check(not output_gate(eta, scores, np.array(bad), 0.13, 2).passed,
                     f"reject incorrect flags {bad}")
    for value in (0, -1, np.nan, np.inf, -np.inf):
        checks.check(not output_gate(np.array([10, value]), scores, flags, 0.13, 2).passed,
                     f"reject ETA {value}")
    print_result(checks)
    return 0 if checks.passed else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-only", action="store_true", help="Run model-free fixtures only")
    mode.add_argument("--simulate-failure", action="store_true", help="Make items constant in memory")
    parser.add_argument("--min-minority-share", type=float, default=DEFAULT_SHARE,
                        help="Minimum training minority fraction in (0, 0.5], default 0.05")
    args = parser.parse_args()
    if not valid_share(args.min_minority_share):
        parser.error("--min-minority-share must be in (0, 0.5]")
    if args.check_only:
        return check_only()
    return run_release(args.min_minority_share, args.simulate_failure)


if __name__ == "__main__":
    raise SystemExit(main())
