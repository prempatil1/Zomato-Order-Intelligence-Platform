"""Item-based collaborative filtering for the independent, one-based rating panel."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import train_test_split


USERS, RESTAURANTS = 3000, 80
PAIR = ["user_id", "restaurant_id"]


@dataclass
class ItemRecommender:
    users: np.ndarray
    restaurants: np.ndarray
    global_mean: float
    user_means: np.ndarray
    observed: np.ndarray
    centred: np.ndarray
    similarity: np.ndarray


def validate_ratings(ratings: pd.DataFrame, users: int, restaurants: int) -> None:
    """Check the identifiers, rating scale and one observation per pair before indexing."""
    if ratings.empty or not {*PAIR, "rating"}.issubset(ratings.columns):
        raise ValueError("Expected a nonempty panel with user_id, restaurant_id and rating.")
    for column, upper in zip([*PAIR, "rating"], [users, restaurants, 5]):
        values = ratings[column]
        if not pd.api.types.is_integer_dtype(values) or values.isna().any() or not values.between(1, upper).all():
            raise ValueError(f"{column} must contain integers from 1 through {upper}.")
    if ratings.duplicated(PAIR).any():
        raise ValueError("Duplicate user-restaurant pair in fitting or evaluation data.")


def split_ratings(ratings: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split rows in CSV order and reconcile both partitions against the original pair values."""
    validate_ratings(ratings, USERS, RESTAURANTS)
    train, test = train_test_split(ratings, test_size=0.20, random_state=42, shuffle=True)
    restored = pd.concat([train, test]).set_index(PAIR, verify_integrity=True).sort_index()
    pd.testing.assert_frame_equal(restored, ratings.set_index(PAIR).sort_index(), check_exact=True)
    return train, test


def fit_recommender(ratings: pd.DataFrame, users: int = USERS, restaurants: int = RESTAURANTS) -> ItemRecommender:
    """Fit means and column cosines using only the supplied ratings and the declared ID ranges."""
    validate_ratings(ratings, users, restaurants)
    raw = np.full((users, restaurants), np.nan)
    u = ratings["user_id"].to_numpy(dtype=int) - 1
    i = ratings["restaurant_id"].to_numpy(dtype=int) - 1
    raw[u, i] = ratings["rating"]
    observed = ~np.isnan(raw)
    assert observed.sum() == len(ratings) and observed[u, i].all()
    counts = observed.sum(axis=1)
    means = np.divide(np.nansum(raw, axis=1), counts, out=np.full(users, np.nan), where=counts > 0)
    centred = np.where(observed, raw - means[:, None], 0.0)
    norms = np.linalg.norm(centred, axis=0)
    denominator = np.outer(norms, norms)
    similarity = np.divide(centred.T @ centred, denominator, where=denominator > 0,
                           out=np.zeros((restaurants, restaurants)))
    assert centred.shape == (users, restaurants) and similarity.shape == (restaurants, restaurants)
    assert np.isfinite(centred).all() and np.isfinite(similarity).all()
    np.testing.assert_allclose(centred.sum(axis=1), 0, rtol=0, atol=1e-12)
    np.testing.assert_allclose(similarity, similarity.T, rtol=0, atol=1e-12)
    assert (np.abs(similarity) <= 1 + 1e-12).all() and (similarity[norms == 0] == 0).all()
    np.testing.assert_allclose(similarity.diagonal()[norms > 0], 1, rtol=0, atol=1e-12)
    return ItemRecommender(np.arange(1, users + 1), np.arange(1, restaurants + 1),
                           float(ratings["rating"].mean()), means, observed, centred, similarity)


def neighbour_indices(observed: np.ndarray, similarity: np.ndarray, target: int) -> np.ndarray:
    """Get up to ten positions. Ascending positions follow ascending restaurant IDs."""
    candidates = np.flatnonzero(observed & (similarity > 0))
    candidates = candidates[candidates != target]
    order = np.argsort(-similarity[candidates], kind="stable")
    return candidates[order[:10]]


def predict_rating(model: ItemRecommender, user: int, restaurant: int) -> tuple[float, int, str]:
    """Return the unclipped score, neighbour count and prediction method for one panel pair."""
    if not (1 <= user <= len(model.users) and 1 <= restaurant <= len(model.restaurants)):
        raise ValueError("User or restaurant ID is outside the declared panel.")
    u, i = user - 1, restaurant - 1
    mean = model.user_means[u]
    neighbours = neighbour_indices(model.observed[u], model.similarity[i], i)
    if len(neighbours):
        weights = model.similarity[i, neighbours]
        score = mean + np.dot(weights, model.centred[u, neighbours]) / np.abs(weights).sum()
        method = "Positive neighbours"
    elif np.isnan(mean):
        score, method = model.global_mean, "Global mean"
    else:
        score, method = mean, "User mean"
    assert np.isfinite(score)
    return float(score), len(neighbours), method


def evaluate_ratings(model: ItemRecommender, test: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Keep predictions keyed by held-out pairs and verify both RMSEs independently."""
    rows = []
    for user, item in test[PAIR].itertuples(index=False, name=None):
        assert not model.observed[user - 1, item - 1], "Held-out pair found in fitting mask."
        rows.append((user, item, *predict_rating(model, user, item)))
    predictions = pd.DataFrame(rows, columns=[*PAIR, "Score", "Neighbours", "Method"]).set_index(PAIR)
    actual = test.set_index(PAIR)["rating"]
    pd.testing.assert_index_equal(predictions.index, actual.index)
    errors = []
    for name, scores in (("Global mean", np.full(len(actual), model.global_mean)),
                         ("Item-based", predictions["Score"].to_numpy())):
        rmse = float(np.sqrt(np.mean((actual.to_numpy() - scores) ** 2)))
        np.testing.assert_allclose(rmse, root_mean_squared_error(actual, scores), rtol=0, atol=1e-12)
        errors.append((name, rmse, scores.min(), scores.max(), int(((scores < 1) | (scores > 5)).sum())))
    summary = pd.DataFrame(errors, columns=["Predictor", "RMSE", "Minimum", "Maximum", "Outside 1–5"])
    return summary.set_index("Predictor"), predictions


def rank_candidates(candidates: pd.DataFrame) -> pd.DataFrame:
    """Round only for the final ranking and resolve score ties by ascending restaurant ID."""
    rounded = candidates.assign(Score=candidates["Score"].round(6))
    return rounded.sort_values(["Score", "restaurant_id"], ascending=[False, True]).head(5)


def recommend_five(model: ItemRecommender, user: int) -> pd.DataFrame:
    """Score every unrated restaurant, then return the five highest ranked."""
    history = model.observed[user - 1]
    candidates = [(item, *predict_rating(model, user, item)) for item in model.restaurants[~history]]
    table = rank_candidates(pd.DataFrame(candidates, columns=["restaurant_id", "Score", "Neighbours", "Method"]))
    ids = table["restaurant_id"]
    assert len(ids) == ids.nunique() == 5 and not history[ids.to_numpy() - 1].any()
    keys = list(zip(-table["Score"], ids))
    assert keys == sorted(keys)
    return table.assign(user_id=user, Rated=int(history.sum()), Eligible=len(candidates),
                        User_mean=model.user_means[user - 1], Rank=range(1, 6))[
        ["user_id", "Rated", "Eligible", "User_mean", "Rank", "restaurant_id", "Score", "Neighbours", "Method"]]


def verify_recommendation_examples() -> None:
    """Check the formula against a small hand-worked panel and adversarial tie cases."""
    panel = pd.DataFrame([(1, 2, 5), (1, 3, 1), (1, 4, 3), (2, 1, 4), (2, 2, 4),
                          (2, 3, 1), (3, 1, 5), (3, 4, 5), (3, 5, 2)], columns=[*PAIR, "rating"])
    model = fit_recommender(panel, users=4, restaurants=8)
    np.testing.assert_array_equal(model.centred[0], [0, 2, -2, 0, 0, 0, 0, 0])
    np.testing.assert_array_equal(model.observed[0], [False, True, True, True, False, False, False, False])
    # Item 1 is (0,1,1,0); item 2 is (2,1,0,0). Their dot product is one.
    np.testing.assert_allclose(model.similarity[0, 1], 1 / np.sqrt(10), atol=1e-12, rtol=0)
    score, count, method = predict_rating(model, 1, 1)
    # Item 3 has negative cosine. The observed, zero-centred item 4 has weight 1/sqrt(2).
    assert (count, method) == (2, "Positive neighbours")
    np.testing.assert_allclose(score, 3 + 2 / (1 + np.sqrt(5)), rtol=0, atol=1e-12)
    assert (model.similarity[5] == 0).all() and predict_rating(model, 1, 6) == (3, 0, "User mean")
    assert predict_rating(model, 4, 1) == (30 / 9, 0, "Global mean")
    # Eleven equal eligible weights compete for ten slots; the target (position 0) is excluded.
    weights = np.array([1.0] * 12 + [0.0, -0.5])
    np.testing.assert_array_equal(neighbour_indices(np.ones(14, dtype=bool), weights, 0), np.arange(1, 11))
    weights[1:12] = 0.5
    weights[11] = np.nextafter(0.5, 1.0)
    np.testing.assert_array_equal(neighbour_indices(np.ones(14, dtype=bool), weights, 0), [11, *range(1, 10)])
    tie = pd.DataFrame({"restaurant_id": [2, 1], "Score": [4.0000004, 4.0000001]})
    assert rank_candidates(tie)["restaurant_id"].tolist() == [1, 2]
    assert set(recommend_five(model, 1)["restaurant_id"]) == {1, 5, 6, 7, 8}
