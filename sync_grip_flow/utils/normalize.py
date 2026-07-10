from __future__ import annotations

import numpy as np


def zscore(values: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Return a z-scored copy of a 1D numeric array.

    If the input has near-zero variance, zeros are returned so downstream code
    can continue without producing NaNs.
    """
    array = np.asarray(values, dtype=float)
    if array.ndim != 1:
        raise ValueError(f"Expected a 1D array, got shape {array.shape}.")
    if array.size == 0:
        return array.copy()

    mean = float(np.mean(array))
    std = float(np.std(array))
    if std < eps:
        return np.zeros_like(array, dtype=float)
    return (array - mean) / std


def has_low_variance(values: np.ndarray, eps: float = 1e-8) -> bool:
    """Return True when a motion signal is effectively flat."""
    array = np.asarray(values, dtype=float)
    if array.size == 0:
        return True
    return float(np.std(array)) < eps
