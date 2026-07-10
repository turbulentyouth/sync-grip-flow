from __future__ import annotations

import json
from collections.abc import Mapping
from importlib import import_module
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def _is_missing_import_target(exc: ModuleNotFoundError, module_name: str) -> bool:
    missing_name = exc.name
    return missing_name is not None and (
        missing_name == module_name or module_name.startswith(f"{missing_name}.")
    )


def _import_lerobot_dataset():
    module_names = (
        "lerobot.datasets.lerobot_dataset",
        "lerobot.common.datasets.lerobot_dataset",
    )
    missing_targets: list[str] = []

    for module_name in module_names:
        try:
            module = import_module(module_name)
        except ModuleNotFoundError as exc:
            if _is_missing_import_target(exc, module_name):
                missing_targets.append(module_name)
                continue
            raise RuntimeError(
                "LeRobot is installed, but importing it failed because dependency "
                f"{exc.name!r} is missing. Install project dependencies with "
                "`python3 -m pip install -r requirements.txt`, or install the missing "
                "package directly."
            ) from exc
        except ImportError as exc:
            raise RuntimeError(f"Failed to import {module_name}: {exc}") from exc

        try:
            return module.LeRobotDataset
        except AttributeError as exc:
            raise RuntimeError(f"{module_name} does not expose LeRobotDataset.") from exc

    tried = ", ".join(missing_targets)
    raise RuntimeError(
        "Please install LeRobot or run this script inside a LeRobot environment. "
        f"Tried: {tried}."
    )


def _read_repo_id(dataset_path: Path) -> str:
    info_path = dataset_path / "meta" / "info.json"
    if info_path.exists():
        try:
            with info_path.open("r", encoding="utf-8") as file:
                info = json.load(file)
            repo_id = info.get("repo_id")
            if isinstance(repo_id, str) and repo_id:
                return repo_id
        except (OSError, json.JSONDecodeError):
            pass
    return dataset_path.name


def _is_explicit_local_path(value: str) -> bool:
    return value.startswith(("~", ".", "/"))


def _normalize_dataset_repo_id(dataset_ref: str) -> str:
    dataset_ref = dataset_ref.strip()
    if not dataset_ref:
        raise ValueError("dataset_repo_id must not be empty.")

    path = Path(dataset_ref).expanduser()
    if path.exists():
        return _read_repo_id(path)
    if _is_explicit_local_path(dataset_ref):
        raise FileNotFoundError(
            "Local dataset paths are no longer used as dataset roots. "
            "Pass a Hugging Face repo id such as 'org/dataset'; LeRobot will "
            "load it from the default cache under ~/.cache/..."
        )

    return dataset_ref


def _open_dataset(dataset_repo_id: str):
    LeRobotDataset = _import_lerobot_dataset()
    repo_id = _normalize_dataset_repo_id(dataset_repo_id)

    attempts = [
        (
            f'LeRobotDataset(repo_id={repo_id!r}, video_backend="pyav")',
            lambda: LeRobotDataset(repo_id=repo_id, video_backend="pyav"),
        ),
        (
            f'LeRobotDataset({repo_id!r}, video_backend="pyav")',
            lambda: LeRobotDataset(repo_id, video_backend="pyav"),
        ),
        (
            f"LeRobotDataset(repo_id={repo_id!r})",
            lambda: LeRobotDataset(repo_id=repo_id),
        ),
        (
            f"LeRobotDataset({repo_id!r})",
            lambda: LeRobotDataset(repo_id),
        ),
    ]

    errors: list[str] = []
    for label, factory in attempts:
        try:
            return factory()
        except TypeError as exc:
            errors.append(f"{label}: {exc}")
        except Exception as exc:  # LeRobot raises several dataset-specific errors.
            errors.append(f"{label}: {type(exc).__name__}: {exc}")

    details = "\n".join(f"- {error}" for error in errors)
    raise RuntimeError(
        "Could not open LeRobot dataset "
        f"{repo_id!r} from the default Hugging Face/LeRobot cache "
        f"under ~/.cache/...\nTried:\n{details}"
    )


def _to_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach") and hasattr(value, "cpu"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def _to_scalar(value: Any) -> Any:
    array = _to_numpy(value)
    if array.shape == ():
        return array.item()
    if array.size == 1:
        return array.reshape(-1)[0].item()
    return value


def _mapping_keys(mapping: Mapping[str, Any]) -> list[str]:
    return [str(key) for key in mapping.keys()]


def _flatten_keys(value: Any, prefix: str = "") -> list[str]:
    if not isinstance(value, Mapping):
        return []

    keys: list[str] = []
    for key, item in value.items():
        key_str = str(key)
        full_key = f"{prefix}.{key_str}" if prefix else key_str
        keys.append(full_key)
        keys.extend(_flatten_keys(item, full_key))
    return keys


def _available_keys(sample: Mapping[str, Any]) -> str:
    keys = sorted(set(_mapping_keys(sample) + _flatten_keys(sample)))
    return ", ".join(keys)


def _get_sample_value(sample: Mapping[str, Any], key: str) -> Any:
    if key in sample:
        return sample[key]

    current: Any = sample
    for part in key.split("."):
        if not isinstance(current, Mapping) or part not in current:
            available = _available_keys(sample)
            raise KeyError(f"Field {key!r} not found. Available sample keys: {available}")
        current = current[part]
    return current


def _has_sample_key(sample: Mapping[str, Any], key: str) -> bool:
    try:
        _get_sample_value(sample, key)
    except KeyError:
        return False
    return True


def _image_to_rgb_uint8(image: Any) -> np.ndarray:
    array = _to_numpy(image)

    if array.ndim == 3 and array.shape[0] in (1, 3, 4) and array.shape[-1] not in (1, 3, 4):
        array = np.moveaxis(array, 0, -1)
    if array.ndim == 2:
        array = np.repeat(array[:, :, None], 3, axis=2)
    if array.ndim != 3:
        raise ValueError(f"Expected image with 2 or 3 dimensions, got shape {array.shape}.")

    if array.shape[2] == 1:
        array = np.repeat(array, 3, axis=2)
    elif array.shape[2] == 4:
        array = array[:, :, :3]
    elif array.shape[2] != 3:
        raise ValueError(f"Expected image with 1, 3, or 4 channels, got shape {array.shape}.")

    if np.issubdtype(array.dtype, np.floating):
        max_value = float(np.nanmax(array)) if array.size else 0.0
        min_value = float(np.nanmin(array)) if array.size else 0.0
        if min_value >= 0.0 and max_value <= 1.5:
            array = array * 255.0
        array = np.nan_to_num(array, nan=0.0, posinf=255.0, neginf=0.0)

    return np.clip(array, 0, 255).astype(np.uint8, copy=False)


def _state_to_1d(value: Any) -> np.ndarray:
    array = _to_numpy(value).astype(float, copy=False)
    if array.ndim == 0:
        array = array.reshape(1)
    return array.reshape(-1)


def _index_array(value: Any) -> np.ndarray:
    array = _to_numpy(value)
    return array.reshape(-1).astype(int)


def _episode_indices_from_data_index(dataset: Any, episode_index: int) -> list[int] | None:
    candidates = [
        getattr(dataset, "episode_data_index", None),
        getattr(getattr(dataset, "meta", None), "episode_data_index", None),
    ]

    for data_index in candidates:
        if data_index is None:
            continue
        if isinstance(data_index, Mapping) and "from" in data_index and "to" in data_index:
            starts = _index_array(data_index["from"])
            ends = _index_array(data_index["to"])
            if 0 <= episode_index < len(starts):
                return list(range(int(starts[episode_index]), int(ends[episode_index])))
        if hasattr(data_index, "loc"):
            try:
                row = data_index.loc[episode_index]
                return list(range(int(row["from"]), int(row["to"])))
            except Exception:
                continue

    return None


def _episode_indices_by_scan(dataset: Any, episode_index: int) -> list[int]:
    indices: list[int] = []
    saw_episode_field = False
    length = len(dataset)

    for index in range(length):
        sample = dataset[index]
        if not isinstance(sample, Mapping):
            raise TypeError(f"Dataset sample at index {index} is not mapping-like.")
        if _has_sample_key(sample, "episode_index"):
            saw_episode_field = True
            if int(_to_scalar(_get_sample_value(sample, "episode_index"))) == episode_index:
                indices.append(index)

    if not saw_episode_field and episode_index == 0:
        return list(range(length))
    return indices


def _episode_row_from_meta(dataset: Any, episode_index: int) -> Mapping[str, Any] | None:
    episodes = getattr(getattr(dataset, "meta", None), "episodes", None)
    if episodes is None:
        return None

    try:
        candidate = episodes[episode_index]
    except Exception:
        candidate = None
    if isinstance(candidate, Mapping):
        try:
            candidate_index = int(_to_scalar(candidate.get("episode_index", episode_index)))
        except Exception:
            candidate_index = episode_index
        if candidate_index == episode_index:
            return candidate

    try:
        length = len(episodes)
    except Exception:
        return None

    for index in range(length):
        try:
            row = episodes[index]
        except Exception:
            continue
        if not isinstance(row, Mapping) or "episode_index" not in row:
            continue
        if int(_to_scalar(row["episode_index"])) == episode_index:
            return row
    return None


def _episode_indices_from_meta_episodes(dataset: Any, episode_index: int) -> list[int] | None:
    row = _episode_row_from_meta(dataset, episode_index)
    if row is None:
        return None
    if "dataset_from_index" in row and "dataset_to_index" in row:
        start = int(_to_scalar(row["dataset_from_index"]))
        end = int(_to_scalar(row["dataset_to_index"]))
        return list(range(start, end))
    return None


def _episode_indices(dataset: Any, episode_index: int) -> list[int]:
    if episode_index < 0:
        raise ValueError("episode_index must be non-negative.")

    indices = _episode_indices_from_data_index(dataset, episode_index)
    if indices is None:
        indices = _episode_indices_from_meta_episodes(dataset, episode_index)
    if indices is None:
        indices = _episode_indices_by_scan(dataset, episode_index)
    if not indices:
        raise ValueError(f"No samples found for episode_index={episode_index}.")
    return indices


def _dataset_keys(dataset: Any) -> list[str]:
    keys: set[str] = set()

    features = getattr(dataset, "features", None)
    if isinstance(features, Mapping):
        keys.update(str(key) for key in features.keys())

    hf_dataset = getattr(dataset, "hf_dataset", None)
    column_names = getattr(hf_dataset, "column_names", None)
    if column_names is not None:
        keys.update(str(key) for key in column_names)

    video_keys = getattr(getattr(dataset, "meta", None), "video_keys", None)
    if video_keys is not None:
        keys.update(str(key) for key in video_keys)

    return sorted(keys)


def _available_dataset_keys(dataset: Any) -> str:
    return ", ".join(_dataset_keys(dataset))


def _hf_dataset_batch(hf_dataset: Any, indices: list[int]) -> Mapping[str, Any]:
    try:
        batch = hf_dataset[indices]
    except Exception:
        rows = [hf_dataset[index] for index in indices]
        keys = set().union(*(row.keys() for row in rows if isinstance(row, Mapping)))
        batch = {key: [row[key] for row in rows] for key in keys}
    if not isinstance(batch, Mapping):
        raise TypeError("LeRobot hf_dataset did not return mapping-like rows.")
    return batch


def _video_keys(dataset: Any) -> list[str]:
    video_keys = getattr(getattr(dataset, "meta", None), "video_keys", None)
    if video_keys is None:
        return []
    return [str(key) for key in video_keys]


def _video_file_path(dataset: Any, episode_index: int, camera_key: str) -> Path:
    meta = getattr(dataset, "meta", None)
    if meta is None or not hasattr(meta, "get_video_file_path"):
        raise RuntimeError("LeRobot dataset metadata does not expose video file paths.")
    root = Path(getattr(dataset, "root"))
    return root / meta.get_video_file_path(episode_index, camera_key)


def _video_file_start_index(
    dataset: Any, camera_key: str, episode_row: Mapping[str, Any]
) -> int:
    start = int(_to_scalar(episode_row.get("dataset_from_index", 0)))
    chunk_key = f"videos/{camera_key}/chunk_index"
    file_key = f"videos/{camera_key}/file_index"
    if chunk_key not in episode_row or file_key not in episode_row:
        return start

    chunk_index = int(_to_scalar(episode_row[chunk_key]))
    file_index = int(_to_scalar(episode_row[file_key]))
    episodes = getattr(getattr(dataset, "meta", None), "episodes", None)
    if episodes is None:
        return start

    try:
        length = len(episodes)
    except Exception:
        return start

    for index in range(length):
        try:
            row = episodes[index]
        except Exception:
            continue
        if not isinstance(row, Mapping):
            continue
        if chunk_key not in row or file_key not in row or "dataset_from_index" not in row:
            continue
        same_file = (
            int(_to_scalar(row[chunk_key])) == chunk_index
            and int(_to_scalar(row[file_key])) == file_index
        )
        if same_file:
            start = min(start, int(_to_scalar(row["dataset_from_index"])))
    return start


def _load_video_frames_opencv(video_path: Path, frame_indices: list[int]) -> list[np.ndarray]:
    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")
    if not frame_indices:
        return []

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV could not open video file: {video_path}")

    try:
        indices = [int(index) for index in frame_indices]
        if min(indices) < 0:
            raise ValueError(f"Video frame indices must be non-negative, got {indices[:5]}.")

        frames: list[np.ndarray] = []
        contiguous = indices == list(range(indices[0], indices[0] + len(indices)))
        if contiguous:
            if indices[0] > 0:
                cap.set(cv2.CAP_PROP_POS_FRAMES, indices[0])
            for frame_index in indices:
                ok, frame = cap.read()
                if not ok or frame is None:
                    raise RuntimeError(f"Could not read frame {frame_index} from {video_path}.")
                frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        else:
            for frame_index in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
                ok, frame = cap.read()
                if not ok or frame is None:
                    raise RuntimeError(f"Could not read frame {frame_index} from {video_path}.")
                frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    finally:
        cap.release()

    return frames


def _load_episode_samples_from_cached_video(
    dataset: Any, episode_index: int, camera_key: str, state_key: str
) -> tuple[list[np.ndarray], np.ndarray, np.ndarray | None] | None:
    video_keys = _video_keys(dataset)
    if not video_keys:
        return None
    if camera_key not in video_keys:
        available = _available_dataset_keys(dataset)
        raise KeyError(f"Field {camera_key!r} not found. Available dataset keys: {available}")

    hf_dataset = getattr(dataset, "hf_dataset", None)
    column_names = getattr(hf_dataset, "column_names", None)
    if hf_dataset is None or column_names is None:
        return None
    if state_key not in column_names:
        available = _available_dataset_keys(dataset)
        raise KeyError(f"Field {state_key!r} not found. Available dataset keys: {available}")

    episode_row = _episode_row_from_meta(dataset, episode_index)
    if episode_row is None:
        return None

    indices = _episode_indices(dataset, episode_index)
    batch = _hf_dataset_batch(hf_dataset, indices)
    states = [_state_to_1d(value) for value in batch[state_key]]
    try:
        state_array = np.stack(states, axis=0)
    except ValueError as exc:
        shapes = [state.shape for state in states]
        raise ValueError(f"State shapes are inconsistent across episode: {shapes}") from exc

    timestamps = None
    if "timestamp" in batch:
        timestamps = np.asarray([float(_to_scalar(value)) for value in batch["timestamp"]], dtype=float)

    video_path = _video_file_path(dataset, episode_index, camera_key)
    file_start = _video_file_start_index(dataset, camera_key, episode_row)
    frame_indices = [index - file_start for index in indices]
    frames = _load_video_frames_opencv(video_path, frame_indices)
    return frames, state_array, timestamps


def load_episode_samples(
    dataset_repo_id: str, episode_index: int, camera_key: str, state_key: str
) -> tuple[list[np.ndarray], np.ndarray, np.ndarray | None]:
    """Load RGB frames, states, and optional timestamps from one LeRobot episode."""
    dataset = _open_dataset(dataset_repo_id)
    direct_samples = _load_episode_samples_from_cached_video(
        dataset, episode_index, camera_key, state_key
    )
    if direct_samples is not None:
        return direct_samples

    indices = _episode_indices(dataset, episode_index)

    frames: list[np.ndarray] = []
    states: list[np.ndarray] = []
    timestamps: list[float] = []
    has_timestamp: bool | None = None

    for dataset_index in indices:
        sample = dataset[dataset_index]
        if not isinstance(sample, Mapping):
            raise TypeError(f"Dataset sample at index {dataset_index} is not mapping-like.")

        try:
            frame_value = _get_sample_value(sample, camera_key)
            state_value = _get_sample_value(sample, state_key)
        except KeyError as exc:
            raise KeyError(f"{exc} Dataset index: {dataset_index}.") from exc

        frames.append(_image_to_rgb_uint8(frame_value))
        states.append(_state_to_1d(state_value))

        sample_has_timestamp = _has_sample_key(sample, "timestamp")
        if has_timestamp is None:
            has_timestamp = sample_has_timestamp
        if sample_has_timestamp:
            timestamps.append(float(_to_scalar(_get_sample_value(sample, "timestamp"))))

    try:
        state_array = np.stack(states, axis=0)
    except ValueError as exc:
        shapes = [state.shape for state in states]
        raise ValueError(f"State shapes are inconsistent across episode: {shapes}") from exc

    timestamp_array: np.ndarray | None
    if has_timestamp and len(timestamps) == len(indices):
        timestamp_array = np.asarray(timestamps, dtype=float)
    else:
        timestamp_array = None

    return frames, state_array, timestamp_array
