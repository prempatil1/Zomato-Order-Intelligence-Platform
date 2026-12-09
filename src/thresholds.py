"""Shared cancellation decision rule for evaluation and order-time scoring."""

import numpy as np
from numpy.typing import ArrayLike


DECISION_RULE = "probability >= threshold"


def cancellation_flags(probabilities: ArrayLike, threshold: float) -> np.ndarray:
    """Return one boolean flag per class-1 probability, including equality at the cutoff."""
    scores = np.asarray(probabilities, dtype=float)
    if scores.ndim != 1 or not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise ValueError("Expected a one-dimensional array of finite probabilities in [0, 1].")
    if not 0 <= threshold <= 1:
        raise ValueError("The cancellation threshold must be in [0, 1].")
    return scores >= threshold
