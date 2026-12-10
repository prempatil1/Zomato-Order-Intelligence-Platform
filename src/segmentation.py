"""Descriptive customer segmentation on the complete, ID-aligned customer panel."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.spatial.distance import is_valid_dm, pdist, squareform
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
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


def verify_task1_checkpoint(result: SegmentationResult) -> None:
    """Compare this run with the verified eight-decimal Task 1 results."""
    assert result.selected_k == 3, "The selected K differs from the verified Task 1 checkpoint."
    metrics = result.metrics
    observed = [metrics.at[3, "WCSS"], metrics.at[3, "Dunn"],
                metrics.at[3, "Decrease (%)"], metrics.at[4, "Decrease (%)"]]
    np.testing.assert_allclose(observed, [900.64264658, 0.33418249, 74.89177667, 9.86541608],
                               rtol=0, atol=1e-7, err_msg="Task 1 checkpoint mismatch")


def segment_profiles(result: SegmentationResult) -> tuple[pd.DataFrame, float]:
    """Return counts, shares, original-unit means and the largest centroid rounding difference."""
    original, labels = result.original, result.labels
    pd.testing.assert_index_equal(original.index, labels.index)
    pd.testing.assert_index_equal(result.standardised.index, labels.index)
    np.testing.assert_array_equal(labels, result.model.labels_)
    groups = original.groupby(labels, sort=True)
    means = groups.mean()
    counts = groups.size()
    np.testing.assert_array_equal(means.index, np.arange(result.selected_k))
    assert len(counts) == 3 and counts.gt(0).all() and counts.sum() == len(original) == 1800
    shares = 100 * counts / len(original)
    np.testing.assert_allclose(shares.sum(), 100, rtol=0, atol=1e-10)
    assert np.isfinite(means.to_numpy()).all(), "A segment feature mean is nonfinite."
    weighted_mean = np.average(means, axis=0, weights=counts)
    np.testing.assert_allclose(weighted_mean, original.mean(), rtol=0, atol=1e-8)
    centers = result.scaler.inverse_transform(result.model.cluster_centers_)
    difference = float(np.abs(centers - means.to_numpy()).max())
    np.testing.assert_allclose(centers, means, rtol=0, atol=1e-8,
                               err_msg=f"Fitted centre differs from assigned mean by up to {difference:g}")
    profile = means.copy()
    profile.insert(0, "Customers", counts)
    profile.insert(1, "Panel (%)", shares)
    return profile, difference


def interpret_profiles(result: SegmentationResult, profiles: pd.DataFrame) -> pd.DataFrame:
    """Name groups by order frequency and their most distinctive other measured behaviour."""
    overall = result.original.mean()
    # Scaling the differences prevents basket values in rupees from dominating shares.
    deviations = (profiles[FEATURES] - overall) / result.scaler.scale_
    ranks = profiles["monthly_orders"].rank(method="average")
    frequency_names = {1: "Occasional", 2: "Mid-frequency", 3: "Frequent"}
    choices = {
        ("avg_order_value_inr", True): ("large-basket buyers", "Pilot a premium bundle for this group."),
        ("avg_order_value_inr", False): ("small-basket buyers", "Test a low-priced side dish at checkout."),
        ("promo_share", True): ("promotion users", "Test a targeted voucher with a holdout group."),
        ("promo_share", False): ("low-promotion buyers", "Test a reorder reminder at the regular price."),
        ("late_night_share", True): ("late-night buyers", "Pilot extended availability at night."),
        ("late_night_share", False): ("earlier-hour buyers", "Test a reorder reminder before the late-night window."),
    }
    rows = []
    for cluster, row in profiles.iterrows():
        differences = deviations.loc[cluster, FEATURES[1:]]
        strength = differences.abs().sort_values(ascending=False, kind="stable")
        feature = strength.index[0]
        frequency = frequency_names.get(ranks.at[cluster], "Similar-frequency")
        descriptor, action = choices[feature, differences.at[feature] > 0]
        reason = (f"{row['monthly_orders']:.2f} orders/month vs panel {overall['monthly_orders']:.2f} "
                  f"(rank {ranks.at[cluster]:g}/3, low to high). {feature} {row[feature]:.4f} "
                  f"vs panel {overall[feature]:.4f} ({differences.at[feature]:+.2f} SD).")
        if strength.iloc[0] - strength.iloc[1] < 0.05 or ranks.duplicated(keep=False).at[cluster]:
            reason += " Review the label because behaviours or frequency ranks are close or tied."
        rows.append((f"{frequency} {descriptor}", reason, action))
    interpretations = pd.DataFrame(rows, index=profiles.index, columns=["Segment", "Evidence", "Proposed pilot"])
    repeated = interpretations["Segment"].duplicated(keep=False)
    for cluster in interpretations.index[repeated]:
        interpretations.at[cluster, "Segment"] += f" (cluster {cluster}, review)"
    return interpretations


@dataclass
class SegmentProjection:
    """Audited variance and centroid tables from the one customer-level PCA fit."""

    variance: pd.DataFrame
    components_95: int
    coordinates: pd.DataFrame
    max_difference: float


def project_segments(result: SegmentationResult) -> SegmentProjection:
    """Fit PCA on all standardised customers and project the existing fitted centroids."""
    matrix = result.standardised
    assert matrix.shape == (1800, 4) and list(matrix.columns) == FEATURES
    pd.testing.assert_index_equal(matrix.index, result.labels.index)
    pca = PCA(n_components=4, svd_solver="full")
    components = ["PC1", "PC2", "PC3", "PC4"]
    scores = pd.DataFrame(pca.fit_transform(matrix), index=matrix.index, columns=components)
    pd.testing.assert_index_equal(scores.index, result.labels.index)
    assert scores.shape == (1800, 4) and np.isfinite(scores.to_numpy()).all()
    ratios = pca.explained_variance_ratio_
    for output in (ratios, pca.explained_variance_, pca.components_, pca.mean_, pca.singular_values_):
        assert np.isfinite(output).all(), "Nonfinite PCA output."
    assert (ratios >= 0).all() and (np.diff(pca.explained_variance_) <= 0).all()
    np.testing.assert_allclose(ratios.sum(), 1, rtol=0, atol=1e-10)
    np.testing.assert_allclose(pca.components_ @ pca.components_.T, np.eye(4), rtol=0, atol=1e-10)
    cumulative = np.cumsum(ratios)
    needed = int(np.searchsorted(cumulative, 0.95)) + 1
    assert 1 <= needed <= 4 and cumulative[needed - 1] >= 0.95
    assert needed == 1 or cumulative[needed - 2] < 0.95
    variance = pd.DataFrame({"Variance ratio": ratios, "Variance (%)": 100 * ratios,
                             "Cumulative (%)": 100 * cumulative}, index=pd.Index(components, name="Component"))

    centers = pd.DataFrame(result.model.cluster_centers_, columns=FEATURES,
                           index=pd.RangeIndex(result.selected_k, name="cluster"))
    coordinates = pd.DataFrame(pca.transform(centers)[:, :2], index=centers.index, columns=components[:2])
    assert coordinates.shape == (3, 2) and np.isfinite(coordinates.to_numpy()).all()
    group_means = scores[components[:2]].groupby(result.labels, sort=True).mean()
    np.testing.assert_array_equal(coordinates.index, group_means.index)
    difference = float(np.abs(coordinates.to_numpy() - group_means.to_numpy()).max())
    np.testing.assert_allclose(coordinates, group_means, rtol=0, atol=1e-8,
                               err_msg=f"Projected centre differs from mean customer score by up to {difference:g}")
    return SegmentProjection(variance, needed, coordinates, difference)
