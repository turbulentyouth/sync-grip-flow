from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from sync_grip_flow.analysis.judge import judge_sync_status
from sync_grip_flow.analysis.lag import estimate_lag
from sync_grip_flow.data.lerobot_loader import load_episode_samples
from sync_grip_flow.flow.optical_flow import compute_flow_motion_strength
from sync_grip_flow.motion.state_motion import compute_state_motion_strength
from sync_grip_flow.utils.io import ensure_output_dir, save_json, save_motion_csv


@dataclass
class SyncGripFlowConfig:
    """Configuration for one sync-grip-flow analysis run."""

    dataset_repo_id: str
    camera_key: str
    episode_index: int
    output_dir: str
    state_key: str = "observation.state"
    max_lag: int = 10
    flow_percentile: float = 90.0
    resize_width: int | None = 320
    position_indices: list[int] | None = None
    rotation_indices: list[int] | None = None
    gripper_indices: list[int] | None = None
    roi: tuple[int, int, int, int] | None = None
    normalize_components: bool = True


def _align_motion_lengths(
    image_motion: np.ndarray, state_motion: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    length = min(image_motion.size, state_motion.size)
    if length < 2:
        raise ValueError(
            "Need at least two aligned motion samples for lag estimation; "
            f"got image={image_motion.size}, state={state_motion.size}."
        )
    return image_motion[:length], state_motion[:length]


def run_sync_grip_flow(config: SyncGripFlowConfig) -> dict:
    """Run the full sync-grip-flow pipeline and return the report payload."""
    output_dir = ensure_output_dir(config.output_dir)

    frames, states, timestamps = load_episode_samples(
        dataset_repo_id=config.dataset_repo_id,
        episode_index=config.episode_index,
        camera_key=config.camera_key,
        state_key=config.state_key,
    )

    image_motion = compute_flow_motion_strength(
        frames,
        percentile=config.flow_percentile,
        resize_width=config.resize_width,
        roi=config.roi,
    )
    state_motion = compute_state_motion_strength(
        states,
        position_indices=config.position_indices,
        rotation_indices=config.rotation_indices,
        gripper_indices=config.gripper_indices,
        normalize_components=config.normalize_components,
    )
    image_motion, state_motion = _align_motion_lengths(image_motion, state_motion)

    lag_report = estimate_lag(image_motion, state_motion, max_lag=config.max_lag)
    judgement = judge_sync_status(lag_report)
    report = {
        **lag_report,
        **judgement,
        "episode_index": config.episode_index,
        "dataset_repo_id": config.dataset_repo_id,
        "camera_key": config.camera_key,
        "state_key": config.state_key,
        "frames": len(frames),
        "motion_pairs": int(image_motion.size),
        "state_dim": int(states.shape[1]),
        "flow_percentile": float(config.flow_percentile),
        "resize_width": config.resize_width,
        "max_lag": int(config.max_lag),
    }

    save_motion_csv(
        output_dir / "flow_motion.csv",
        image_motion,
        value_column="flow_motion",
        timestamps=timestamps,
    )
    save_motion_csv(
        output_dir / "state_motion.csv",
        state_motion,
        value_column="state_motion",
        timestamps=timestamps,
    )
    save_json(output_dir / "sync_report.json", report)

    from sync_grip_flow.visualization.plots import plot_motion_compare

    plot_motion_compare(image_motion, state_motion, report, str(output_dir / "motion_compare.png"))

    return report


def print_summary(report: dict, output_dir: str) -> None:
    """Print a concise terminal summary for one completed run."""
    print(f"Episode: {report['episode_index']}")
    print(f"Camera: {report['camera_key']}")
    print(f"State: {report['state_key']}")
    print(f"Frames: {report['frames']}")
    print(f"Motion pairs: {report['motion_pairs']}")
    print(f"Best lag: {report['best_lag']} frames")
    print(f"Best corr: {report['best_corr']:.3f}")
    print(f"Peak margin: {report['peak_margin']:.3f}")
    print(f"Status: {report['status']}")
    if report.get("reasons"):
        print("Reasons:")
        for reason in report["reasons"]:
            print(f"  - {reason}")
    print(f"Output: {output_dir}")
