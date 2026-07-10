import numpy as np

from sync_grip_flow.analysis.lag import estimate_lag


def test_estimate_lag_detects_state_delay():
    a = np.array([0, 0, 1, 5, 9, 5, 1, 0, 0], dtype=float)
    b = np.array([0, 0, 0, 1, 5, 9, 5, 1, 0], dtype=float)

    report = estimate_lag(a, b, max_lag=3)

    assert report["best_lag"] == 1
    assert report["best_corr"] > 0.95
