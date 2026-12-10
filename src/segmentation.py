"""Descriptive customer segmentation on the complete, ID-aligned customer panel."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.spatial.distance import is_valid_dm, pdist, squareform
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


FEATURES = ["monthly_orders", "avg_order_value_inr", "promo_share", "late_night_share"]
K_VALUES = range(2, 8)
ELBOW_MARGIN = 0.05  # Fraction of the observed WCSS span; a descriptive tie band.


@dataclass
class SegmentationResult:
    """Rows use original customer-ID order. Centroids are model.cluster_centers_ in standardised units."""

    original: pd.DataFrame
    standardised: pd.DataFrame
    scaler: StandardScaler
    metrics: pd.DataFrame
    elbow_candidates: tuple[int, ...]
    selected_k: int
    model: KMeans
    labels: pd.Series


def customer_features(customers: pd.DataFrame) -> pd.DataFrame:
    """Validate the customer panel and copy the four original measurements in file order."""
    required = ["customer_id", *FEATURES]
    if not customers.columns.is_unique or not set(required).issubset(customers.columns):
        raise ValueError(f"Expected unique column names including {required}.")
    ids = customers["customer_id"]
    if len(ids) != 1800 or ids.isna().any() or ids.astype(str).str.strip().eq("").any() or not ids.is_unique:
        raise ValueError("Expected exactly 1,800 unique, non-missing customer IDs.")
    frame = customers.set_index("customer_id").loc[:, FEATURES].copy()
    if not all(dtype.kind in "iuf" for dtype in frame.dtypes):
        raise ValueError("All four behavioural features must be real numeric columns.")
    if frame.isna().any().any() or not np.isfinite(frame.to_numpy(dtype=float)).all():
        raise ValueError("Clustering features contain missing or infinite values.")
    if (frame[["monthly_orders", "avg_order_value_inr"]] < 0).any().any():
        raise ValueError("Ordering frequency and basket values must be nonnegative.")
    for feature in ("promo_share", "late_night_share"):
        if not frame[feature].between(0, 1).all():
            raise ValueError(f"{feature} must be in [0, 1].")
    if frame.nunique().min() < 2:
        raise ValueError("Cannot standardise a constant clustering feature to unit variance.")
    pd.testing.assert_index_equal(frame.index, pd.Index(ids))
    return frame


def dunn_index(distances: np.ndarray, labels: np.ndarray) -> tuple[float, float, float]:
    """Return nearest cross-cluster distance, widest within-cluster diameter and their ratio."""
    labels = np.asarray(labels)
    if labels.ndim != 1 or distances.shape != (labels.size, labels.size):
        raise ValueError("Expected one label per row and column of a square distance matrix.")
    if not is_valid_dm(distances) or not np.isfinite(distances).all() or (distances < 0).any():
        raise ValueError("Expected finite symmetric nonnegative distances with a zero diagonal.")
    if pd.isna(labels).any() or np.unique(labels).size < 2:
        raise ValueError("Dunn separation requires valid labels for at least two clusters.")
    different = labels[:, None] != labels[None, :]
    separation = float(distances[different].min())
    same = ~different
    np.fill_diagonal(same, False)
    # Singletons have diameter zero. The ratio is undefined if every diameter is zero.
    diameter = float(distances[same].max(initial=0.0))
    if diameter == 0:
        raise ValueError("Dunn index is undefined because the maximum cluster diameter is zero.")
    return separation, diameter, separation / diameter


def verify_dunn_example() -> tuple[float, float, float]:
    """Check a hand-solvable example and repeat with the two label names exchanged."""
    points = np.array([[0.0], [2.0], [7.0], [10.0]])
    distances = squareform(pdist(points, metric="euclidean"))
    labels = np.array([0, 0, 1, 1])
    observed = dunn_index(distances, labels)
    # The closest cross-cluster pair is (2, 7); the wider cluster is (7, 10).
    np.testing.assert_allclose(observed, (5.0, 3.0, 5.0 / 3.0), rtol=1e-12, atol=0)
    np.testing.assert_array_equal(dunn_index(distances, 1 - labels), observed)
    # Coincident points in different clusters give a valid zero separation.
    touching = squareform(pdist(np.array([[0.0], [2.0], [2.0], [5.0]])))
    np.testing.assert_array_equal(dunn_index(touching, labels), (0.0, 3.0, 0.0))
    with np.testing.assert_raises_regex(ValueError, "diameter is zero"):
        dunn_index(distances, np.arange(len(points)))  # All clusters are singletons.
    return observed


def select_k(metrics: pd.DataFrame) -> tuple[int, tuple[int, ...], pd.Series]:
    """Find the elbow below the endpoint line; prefer higher Dunn among comparable bends."""
    wcss = metrics["WCSS"]
    chord = np.linspace(wcss.iloc[0], wcss.iloc[-1], len(wcss))
    span = wcss.max() - wcss.min()
    gap = (chord - wcss) / span if span > 0 else pd.Series(0.0, index=wcss.index)
    interior = gap.iloc[1:-1]
    if interior.max() <= ELBOW_MARGIN:
        candidates = tuple(metrics.index)  # No clear interior elbow. Compare all six by Dunn.
    else:
        candidates = tuple(interior.index[interior >= interior.max() - ELBOW_MARGIN])
    # Index order is increasing K, so idxmax retains the simpler model in an exact tie.
    selected = int(metrics.loc[list(candidates), "Dunn"].idxmax())
    return selected, candidates, gap


def fit_customer_segments(customers: pd.DataFrame) -> SegmentationResult:
    """Fit and verify all six configurations once, retaining the selected fit for later profiling."""
    before = customers.copy(deep=True)
    original = customer_features(customers)
    scaler = StandardScaler()
    matrix = scaler.fit_transform(original.astype("float64"))
    assert matrix.shape == (1800, 4) and np.isfinite(matrix).all()
    np.testing.assert_allclose(matrix.mean(axis=0), 0, rtol=0, atol=1e-10)
    np.testing.assert_allclose(matrix.std(axis=0, ddof=0), 1, rtol=0, atol=1e-10)
    standardised = pd.DataFrame(matrix, index=original.index, columns=FEATURES)
    distances = squareform(pdist(matrix, metric="euclidean"))
    models = {}
    rows = []
    for k in K_VALUES:
        model = KMeans(n_clusters=k, n_init=10, random_state=42, init="k-means++",
                       algorithm="lloyd", max_iter=300, tol=1e-4).fit(standardised)
        labels = model.labels_
        assert labels.shape == (len(original),)
        np.testing.assert_array_equal(np.unique(labels), np.arange(k))
        centers = model.cluster_centers_
        assert centers.shape == (k, len(FEATURES)) and np.isfinite(centers).all()
        manual = float(np.square(matrix - centers[labels]).sum())
        np.testing.assert_allclose(model.inertia_, manual, rtol=1e-10, atol=1e-9)
        separation, diameter, dunn = dunn_index(distances, labels)
        assert np.isfinite([model.inertia_, manual, separation, diameter, dunn]).all()
        rows.append((k, model.inertia_, manual, separation, diameter, dunn))
        models[k] = model

    metrics = pd.DataFrame(rows, columns=["K", "WCSS", "Manual WCSS", "Min inter", "Max diameter", "Dunn"]).set_index("K")
    np.testing.assert_array_equal(metrics.index, list(K_VALUES))
    previous = metrics["WCSS"].shift()
    metrics["Decrease"] = previous - metrics["WCSS"]
    metrics["Decrease (%)"] = 100 * metrics["Decrease"] / previous
    selected, candidates, gaps = select_k(metrics)
    metrics["Elbow gap"] = gaps
    assert selected in K_VALUES
    model = models[selected]
    labels = pd.Series(model.labels_.copy(), index=original.index, name="cluster")
    pd.testing.assert_index_equal(labels.index, standardised.index)
    pd.testing.assert_frame_equal(customers, before, check_exact=True)
    return SegmentationResult(original, standardised, scaler, metrics, candidates, selected, model, labels)
