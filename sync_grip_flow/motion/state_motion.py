from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from sync_grip_flow.utils.normalize import zscore


def _validate_indices(indices: Sequence[int] | None, state_dim: int, name: str) -> list[int] | None:
    if indices is None:
        return None
    normalized = [int(index) for index in indices]
    bad = [index for index in normalized if index < 0 or index >= state_dim]
    if bad:
        raise IndexError(
            f"{name} contains out-of-range indices {bad}; state_dim is {state_dim}."
        )
    return normalized


def _component_norm(deltas: np.ndarray, indices: list[int]) -> np.ndarray:
    component = deltas[:, indices]
    if component.ndim == 1 or component.shape[1] == 1:
        return np.abs(component.reshape(component.shape[0], -1)[:, 0])
    return np.linalg.norm(component, axis=1)


def compute_state_motion_strength(
    states: np.ndarray,
    position_indices: list[int] | None = None,
    rotation_indices: list[int] | None = None,
    gripper_indices: list[int] | None = None,
    normalize_components: bool = True,
) -> np.ndarray:
    """Compute motion strength between adjacent state vectors.

    When no component indices are provided, this returns the Euclidean norm of
    the full state delta. When component indices are provided, each component is
    measured separately and summed, optionally after z-score normalization.
    """
    array = np.asarray(states, dtype=float)
    if array.ndim != 2:
        raise ValueError(f"states must have shape [T, state_dim], got {array.shape}.")
    if array.shape[0] < 2:
        raise ValueError("At least two state samples are required to compute motion.")

    deltas = np.diff(array, axis=0)
    state_dim = array.shape[1]

    position = _validate_indices(position_indices, state_dim, "position_indices")
    rotation = _validate_indices(rotation_indices, state_dim, "rotation_indices")
    gripper = _validate_indices(gripper_indices, state_dim, "gripper_indices")
    components = [indices for indices in (position, rotation, gripper) if indices]

    if not components:
        return np.linalg.norm(deltas, axis=1)

    strengths = [_component_norm(deltas, indices) for indices in components]
    if normalize_components:
        strengths = [zscore(strength) for strength in strengths]

    return np.sum(np.vstack(strengths), axis=0)
