from __future__ import annotations

import argparse
from typing import Sequence

from sync_grip_flow.pipeline import (
    SyncGripFlowConfig,
    print_summary,
    run_sync_grip_flow,
)


def _parse_indices(value: str | None) -> list[int] | None:
    if value is None or value.strip() == "":
        return None
    try:
        return [int(part.strip()) for part in value.split(",") if part.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"Expected comma-separated integer indices, got {value!r}."
        ) from exc


def _parse_roi(value: str | None) -> tuple[int, int, int, int] | None:
    if value is None or value.strip() == "":
        return None
    parts = [part.strip() for part in value.split(",") if part.strip()]
    if len(parts) != 4:
        raise argparse.ArgumentTypeError("ROI must be x,y,width,height.")
    try:
        return tuple(int(part) for part in parts)  # type: ignore[return-value]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"ROI values must be integers, got {value!r}.") from exc


def _parse_resize_width(value: str) -> int | None:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"resize width must be an integer or 0 to disable resize, got {value!r}."
        ) from exc
    if parsed < 0:
        raise argparse.ArgumentTypeError("resize width must be non-negative.")
    return None if parsed == 0 else parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compare LeRobot image optical-flow motion with state motion."
    )
    parser.add_argument(
        "--dataset-repo-id",
        "--dataset-path",
        dest="dataset_repo_id",
        required=True,
        help=(
            "Hugging Face LeRobot dataset repo id. Datasets are loaded from the "
            "default Hugging Face/LeRobot cache under ~/.cache/..."
        ),
    )
    parser.add_argument(
        "--camera-key",
        required=True,
        help="Sample key for the RGB image, e.g. observation.images.left.",
    )
    parser.add_argument(
        "--state-key",
        default="observation.state",
        help="Sample key for robot state, default: observation.state.",
    )
    parser.add_argument("--episode-index", type=int, required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-lag", type=int, default=10)
    parser.add_argument("--flow-percentile", type=float, default=90.0)
    parser.add_argument(
        "--resize-width",
        type=_parse_resize_width,
        default=320,
        help="Resize frames to this width before optical flow; use 0 to disable.",
    )
    parser.add_argument("--position-indices", type=_parse_indices, default=None)
    parser.add_argument("--rotation-indices", type=_parse_indices, default=None)
    parser.add_argument("--gripper-indices", type=_parse_indices, default=None)
    parser.add_argument(
        "--roi",
        type=_parse_roi,
        default=None,
        help="Optional optical-flow ROI as x,y,width,height in original image coordinates.",
    )
    parser.add_argument(
        "--no-normalize-components",
        action="store_true",
        help="Disable z-score normalization before summing selected state components.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    config = SyncGripFlowConfig(
        dataset_repo_id=args.dataset_repo_id,
        camera_key=args.camera_key,
        state_key=args.state_key,
        episode_index=args.episode_index,
        output_dir=args.output_dir,
        max_lag=args.max_lag,
        flow_percentile=args.flow_percentile,
        resize_width=args.resize_width,
        position_indices=args.position_indices,
        rotation_indices=args.rotation_indices,
        gripper_indices=args.gripper_indices,
        roi=args.roi,
        normalize_components=not args.no_normalize_components,
    )
    report = run_sync_grip_flow(config)
    print_summary(report, args.output_dir)


if __name__ == "__main__":
    main()
