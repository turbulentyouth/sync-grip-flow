from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from sync_grip_flow.utils.normalize import zscore


def plot_motion_compare(
    image_motion: np.ndarray,
    state_motion: np.ndarray,
    lag_report: dict,
    output_path: str,
) -> None:
    """Plot z-scored image and state motion curves to a PNG file."""
    image = zscore(np.asarray(image_motion, dtype=float).reshape(-1))
    state = zscore(np.asarray(state_motion, dtype=float).reshape(-1))
    if image.size != state.size:
        raise ValueError(
            f"image_motion and state_motion must have equal length, got {image.size} and {state.size}."
        )

    status = lag_report.get("status", lag_report.get("judgement", {}).get("status", "unknown"))
    title = (
        f"Motion Compare | best_lag={lag_report.get('best_lag')} frames, "
        f"best_corr={float(lag_report.get('best_corr', 0.0)):.3f}, status={status}"
    )

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(12, 5))
    x = np.arange(image.size)
    plt.plot(x, image, label="image optical-flow motion", linewidth=1.6)
    plt.plot(x, state, label="state motion", linewidth=1.6, alpha=0.85)
    plt.axhline(0.0, color="black", linewidth=0.8, alpha=0.35)
    plt.xlabel("Frame pair index")
    plt.ylabel("Z-scored motion strength")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
