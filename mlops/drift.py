"""Part E5. Print reproducible drift evidence without writing any data."""
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src.features import INPUTS


NUMERIC = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load", "promo_used"]
WEATHER = ["clear", "rain", "heavy_rain", "missing"]


def classify(psi: float) -> str:
    if not np.isfinite(psi) or psi < 0:
        raise ValueError("Invalid PSI")
    if psi < 0.1:
        return "No drift"
    return "Monitor" if psi <= 0.2 else "Significant drift"


def stability(expected: np.ndarray, actual: np.ndarray) -> float:
    """Normalize counts first, then add 1e-4 only to zero shares without renormalizing."""
    if expected.shape != actual.shape or min(expected.sum(), actual.sum()) <= 0:
        raise ValueError("Require comparable bins and nonempty populations")
    e, a = expected / expected.sum(), actual / actual.sum()
    e[e == 0] = 1e-4
    a[a == 0] = 1e-4
    return float(np.sum((a - e) * np.log(a / e)))


def numeric_values(series: pd.Series) -> np.ndarray:
    values = series.dropna().to_numpy(dtype=float)
    if not values.size or not np.isfinite(values).all():
        raise ValueError(f"Expected finite observations in {series.name}")
    return values


def reference_edges(values: np.ndarray) -> np.ndarray:
    # Remove duplicate reference quantiles before opening the two outer ends.
    unique = np.unique(np.quantile(values, np.linspace(0, 1, 11)))
    return np.r_[-np.inf, unique[1:-1], np.inf]


def histogram(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    # Right-closed intervals, with both tails included.
    indexes = np.searchsorted(edges[1:-1], values, side="left")
    counts = np.bincount(indexes, minlength=len(edges) - 1)
    assert len(counts) == len(edges) - 1 and counts.sum() == len(values)
    return counts


def weather_counts(series: pd.Series) -> np.ndarray:
    values = series.fillna("missing")
    if not values.isin(WEATHER).all():
        raise ValueError("Unexpected weather category")
    counts = values.value_counts().reindex(WEATHER, fill_value=0).to_numpy(dtype=int)
    assert counts.sum() == len(series)
    return counts


def shifted_copy(test: pd.DataFrame) -> pd.DataFrame:
    shifted = test.copy(deep=True)
    shifted["distance_km"] += 4
    heavy = test["weather"].eq("heavy_rain").fillna(False)
    eligible = test.index[~heavy]
    target = round(len(test) * 0.25)
    selected = np.random.default_rng(42).choice(eligible, target - int(heavy.sum()), replace=False)
    shifted.loc[selected, "weather"] = "heavy_rain"

    changed = shifted["weather"].fillna("missing") != test["weather"].fillna("missing")
    assert len(shifted) == len(test) == 2392 and changed.sum() == 414
    assert not changed[heavy].any() and changed.loc[selected].all()
    assert shifted["weather"].eq("heavy_rain").sum() == target == 598
    assert target / len(shifted) == 0.25
    pd.testing.assert_series_equal(shifted["distance_km"], test["distance_km"] + 4)
    other = test.columns.difference(["weather", "distance_km"])
    pd.testing.assert_frame_equal(shifted[other], test[other])
    return shifted


def compare(reference: pd.DataFrame, actual: pd.DataFrame, bins: dict) -> pd.DataFrame:
    rows = []
    for name in NUMERIC:
        x, y = numeric_values(reference[name]), numeric_values(actual[name])
        edges = bins[name]
        psi = stability(histogram(x, edges), histogram(y, edges))
        ks = ks_2samp(x, y, alternative="two-sided")
        rows.append([name, "Yes" if name in INPUTS else "Not a model feature",
                     len(x), len(y), len(edges) - 1, ks.statistic, ks.pvalue, psi, classify(psi)])
    psi = stability(weather_counts(reference.weather), weather_counts(actual.weather))
    rows.append(["weather", "Yes", reference.weather.count(), actual.weather.count(),
                 4, None, None, psi, classify(psi)])
    return pd.DataFrame(rows, columns=["Feature", "Model input", "Reference observed",
                                       "Actual observed", "Bins", "KS", "p", "PSI", "Decision"])


def fixtures() -> None:
    # The 90th percentile is still zero, so only the two end values survive.
    x = numeric_values(pd.Series([0] * 19 + [1, np.nan]))
    edges = reference_edges(x)
    assert len(x) == 20 and len(edges) == 2
    assert stability(histogram(x, edges), histogram(np.ones(10), edges)) == 0
    edges = reference_edges(np.arange(101))
    assert len(edges) == 11
    counts = histogram(np.array([-50, 10, 200]), edges)
    assert counts[0] == 2 and counts[-1] == 1 and stability(counts, counts) == 0
    assert np.isclose(stability(np.array([1, 0]), np.array([0, 1])),
                      2 * (1 - 1e-4) * np.log(1e4))
    assert weather_counts(pd.Series(["clear", None])).tolist() == [1, 0, 0, 1]
    assert [classify(v) for v in (0.099, 0.1, 0.2, 0.201)] == [
        "No drift", "Monitor", "Monitor", "Significant drift"]


def main() -> None:
    fixtures()
    train = pd.read_csv("data/train.csv")
    test = pd.read_csv("data/test.csv")
    original = test.copy(deep=True)
    assert len(train) == 9568 and len(test) == 2392
    assert train.weather.isna().sum() == 193 and test.weather.isna().sum() == 46
    assert test.weather.eq("heavy_rain").sum() == 184
    shifted = shifted_copy(test)
    pd.testing.assert_frame_equal(test, original)
    print("Fixtures and shift checks passed. Seed 42, +4 km, 414 relabelled, 598/2392 heavy rain.")
    weather = pd.DataFrame({"Category": WEATHER})
    for label, frame in [("Train", train), ("Test", test), ("Shifted", shifted)]:
        counts = weather_counts(frame.weather)
        weather[label] = counts
        weather[label + " share"] = counts / len(frame)
    print(weather.to_markdown(index=False, floatfmt=".8f"))
    bins = {name: reference_edges(numeric_values(train[name])) for name in NUMERIC}
    tables = {}
    for label, frame in [("Original", test), ("Shifted", shifted)]:
        table = compare(train, frame, bins)
        tables[label] = table.set_index("Feature")
        print(f"\nTraining versus {label.lower()}")
        print(table.astype(object).fillna("N/A").to_markdown(index=False, floatfmt=".10g"))
    assert len(bins["promo_used"]) == 2
    assert all(t.loc["promo_used", "PSI"] == 0 for t in tables.values())
    assert tables["Original"]["PSI"].max() <= 0.2, "Unexpected unshifted drift, inspect tables"
    assert tables["Shifted"].loc["distance_km", "PSI"] > 0.2, "Distance drift missed"
    print("Both drift acceptance checks passed.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run verification with assertions enabled")
    main()
