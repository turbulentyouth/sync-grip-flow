from __future__ import annotations

import cv2
import numpy as np
from tqdm import tqdm


def _to_gray(frame: np.ndarray) -> np.ndarray:
    array = np.asarray(frame)
    if array.ndim == 2:
        gray = array
    elif array.ndim == 3 and array.shape[2] == 3:
        gray = cv2.cvtColor(array, cv2.COLOR_RGB2GRAY)
    elif array.ndim == 3 and array.shape[2] == 4:
        gray = cv2.cvtColor(array[:, :, :3], cv2.COLOR_RGB2GRAY)
    else:
        raise ValueError(f"Expected RGB image with shape [H, W, 3], got {array.shape}.")

    if gray.dtype != np.uint8:
        gray = np.clip(gray, 0, 255).astype(np.uint8)
    return gray


def _apply_roi(frame: np.ndarray, roi: tuple[int, int, int, int] | None) -> np.ndarray:
    if roi is None:
        return frame
    x, y, width, height = roi
    if width <= 0 or height <= 0:
        raise ValueError(f"ROI width and height must be positive, got {roi}.")
    if x < 0 or y < 0 or x + width > frame.shape[1] or y + height > frame.shape[0]:
        raise ValueError(f"ROI {roi} is outside image bounds {frame.shape[:2]}.")
    return frame[y : y + height, x : x + width]


def _resize(frame: np.ndarray, resize_width: int | None) -> np.ndarray:
    if resize_width is None:
        return frame
    if resize_width <= 0:
        raise ValueError("resize_width must be positive or None.")
    height, width = frame.shape[:2]
    if width == resize_width:
        return frame
    scale = resize_width / float(width)
    resize_height = max(1, int(round(height * scale)))
    return cv2.resize(frame, (resize_width, resize_height), interpolation=cv2.INTER_AREA)


def compute_flow_motion_strength(
    frames: list[np.ndarray],
    method: str = "farneback",
    percentile: float = 90.0,
    resize_width: int | None = 320,
    roi: tuple[int, int, int, int] | None = None,
) -> np.ndarray:
    """Compute optical-flow motion strength for adjacent RGB frames."""
    if len(frames) < 2:
        raise ValueError("At least two frames are required to compute optical flow.")
    if method.lower() != "farneback":
        raise ValueError(f"Unsupported optical flow method {method!r}; use 'farneback'.")
    if not 0 <= percentile <= 100:
        raise ValueError(f"percentile must be in [0, 100], got {percentile}.")

    prepared = []
    for frame in frames:
        gray = _to_gray(frame)
        gray = _apply_roi(gray, roi)
        gray = _resize(gray, resize_width)
        prepared.append(gray)

    strengths = np.empty(len(prepared) - 1, dtype=float)
    for index in tqdm(range(1, len(prepared)), desc="Computing optical flow"):
        prev = prepared[index - 1]
        curr = prepared[index]
        flow = cv2.calcOpticalFlowFarneback(
            prev,
            curr,
            None,
            pyr_scale=0.5,
            levels=3,
            winsize=15,
            iterations=3,
            poly_n=5,
            poly_sigma=1.2,
            flags=0,
        )
        mag = np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2)
        strengths[index - 1] = float(np.percentile(mag, percentile))

    return strengths
