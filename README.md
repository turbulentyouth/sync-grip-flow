# sync-grip-flow

`sync-grip-flow` reads a LeRobot dataset episode through `LeRobotDataset`, computes image optical-flow motion strength, computes motion strength from `observation.state`, estimates lag/correlation between the two signals, and writes a compact report.

## Install

```bash
bash install.sh auto
```

`install.sh` installs `torch` first from the selected PyTorch wheel index, then installs `requirements.txt`. `requirements.txt` still contains `torch`; because torch is already installed, pip will keep the selected wheel unless the requirement is changed to a conflicting pinned version. The installer supports:

```bash
bash install.sh auto
bash install.sh cpu
bash install.sh cu118
bash install.sh cu126
bash install.sh cu128
bash install.sh rocm63
```

LeRobot is an optional runtime dependency. Run the script in an environment where `lerobot` is installed and can read your dataset from the default Hugging Face/LeRobot cache under your home directory. For LeRobot v3 video datasets, this tool reads `hf_dataset` state/timestamp rows and decodes the selected camera MP4 with OpenCV, avoiding LeRobot's `torchcodec`/`torchvision.io.VideoReader` video backend compatibility issues.

The installer also accepts these environment variables:

- `PYTHON_BIN=/path/to/python` to choose the Python executable.
- `REQUIREMENTS_FILE=requirements.txt` to choose the requirements file.
- `TORCH_PACKAGES="torch torchvision torchaudio"` to override the torch packages installed first.
- `DRY_RUN=1` to print the pip commands without installing packages.

## Usage

```bash
python3 run_sync_grip_flow.py \
  --dataset-repo-id lerobot/my_lerobot_dataset \
  --camera-key observation.images.left_wrist \
  --state-key observation.state \
  --episode-index 0 \
  --output-dir outputs/left_ep0 \
  --max-lag 10 \
  --flow-percentile 90 \
  --resize-width 320
```

Example camera keys depend on the dataset. For `TacVerse/arrange-flowers-0703`, available image keys include `observation.images.left_wrist`, `observation.images.right_wrist`, `observation.images.left_tactile_left`, `observation.images.left_tactile_right`, `observation.images.right_tactile_left`, and `observation.images.right_tactile_right`.

`--dataset-path` is still accepted as a compatibility alias for `--dataset-repo-id`.
If it points at an existing local LeRobot dataset, the repo id is read from
`meta/info.json`, but the dataset itself is still opened by repo id so LeRobot uses
its default Hugging Face cache location. Non-existent explicit local paths such as
`./data/my_dataset` or `/data/my_dataset` are rejected; pass a repo id such as
`org/dataset` instead.

Useful options:

- `--resize-width WIDTH` resizes frames before optical flow; use `0` to disable resizing.
- `--flow-percentile P` selects the optical-flow magnitude percentile, default `90`.
- `--roi x,y,width,height` computes optical flow inside an ROI in original image coordinates.
- `--max-lag N` scans lags from `-N` to `N`, limited internally by the available motion length.
- `--position-indices`, `--rotation-indices`, and `--gripper-indices` accept comma-separated state indices. If none are provided, state motion is the Euclidean norm of the full state delta.
- `--no-normalize-components` disables z-score normalization before summing selected state components.

Outputs are written under `--output-dir`:

- `flow_motion.csv`
- `state_motion.csv`
- `sync_report.json`
- `motion_compare.png`

The CSV files contain one row per adjacent frame pair. When dataset timestamps are available, timestamp columns are included.

## Notes

- Positive lag means state motion is delayed relative to image motion.
- Optical flow uses OpenCV Farneback and reports the requested magnitude percentile, default p90.
- Use `--resize-width 0` to compute optical flow at the original image resolution.
- With selected state components, each component group is measured separately, z-scored by default, and summed.
- Sync status is classified from `best_lag`, `best_corr`, `peak_margin`, and signal-variance warnings. Low correlation or an ambiguous correlation peak is reported as `inconclusive`; a clear offset of at least three frames is reported as `fail`.
