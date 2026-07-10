from __future__ import annotations

import math

import numpy as np

from sync_grip_flow.utils.normalize import has_low_variance, zscore


def _aligned_for_lag(
    image_motion: np.ndarray, state_motion: np.ndarray, lag: int
) -> tuple[np.ndarray, np.ndarray]:
    if lag > 0:
        return image_motion[:-lag], state_motion[lag:]
    if lag < 0:
        offset = -lag
        return image_motion[offset:], state_motion[:-offset]
    return image_motion, state_motion


def _pearson_corr(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 2 or b.size < 2:
        return math.nan
    if has_low_variance(a) or has_low_variance(b):
        return math.nan
    return float(np.corrcoef(a, b)[0, 1])


def estimate_lag(
    image_motion: np.ndarray,
    state_motion: np.ndarray,
    max_lag: int = 10,
) -> dict:
    """Estimate temporal lag by scanning Pearson correlation over frame offsets.

    corr(lag) = corr(image_motion[k], state_motion[k + lag]).
    Positive lag means state motion is delayed relative to image motion.
    """
    image = np.asarray(image_motion, dtype=float).reshape(-1)
    state = np.asarray(state_motion, dtype=float).reshape(-1)
    if image.size != state.size:
        raise ValueError(
            "image_motion and state_motion must have the same length before lag "
            f"estimation, got {image.size} and {state.size}."
        )
    if image.size < 2:
        raise ValueError("At least two motion samples are required to estimate lag.")
    if max_lag < 0:
        raise ValueError("max_lag must be non-negative.")

    warnings: list[str] = []
    if has_low_variance(image):
        warnings.append("Image motion signal variance is too low.")
    if has_low_variance(state):
        warnings.append("State motion signal variance is too low.")

    max_valid_lag = min(int(max_lag), image.size - 2)
    all_lags = list(range(-max_valid_lag, max_valid_lag + 1))
    image_z = zscore(image)
    state_z = zscore(state)

    all_corrs: list[float] = []
    for lag in all_lags:
        aligned_image, aligned_state = _aligned_for_lag(image_z, state_z, lag)
        all_corrs.append(_pearson_corr(aligned_image, aligned_state))

    finite = [(lag, corr) for lag, corr in zip(all_lags, all_corrs) if np.isfinite(corr)]
    if not finite:
        warnings.append("No valid lag correlation could be computed.")
        return {
            "best_lag": 0,
            "best_corr": 0.0,
            "second_best_corr": 0.0,
            "peak_margin": 0.0,
            "all_lags": all_lags,
            "all_corrs": [None if math.isnan(corr) else corr for corr in all_corrs],
            "warnings": warnings,
        }

    best_lag, best_corr = max(finite, key=lambda item: item[1])
    outside_neighbors = [
        corr for lag, corr in finite if abs(lag - best_lag) > 1
    ]
    second_best_corr = max(outside_neighbors) if outside_neighbors else float("-inf")
    if not np.isfinite(second_best_corr):
        second_best_corr = 0.0
    peak_margin = float(best_corr - second_best_corr)

    return {
        "best_lag": int(best_lag),
        "best_corr": float(best_corr),
        "second_best_corr": float(second_best_corr),
        "peak_margin": peak_margin,
        "all_lags": all_lags,
        "all_corrs": [None if math.isnan(corr) else float(corr) for corr in all_corrs],
        "warnings": warnings,
    }
