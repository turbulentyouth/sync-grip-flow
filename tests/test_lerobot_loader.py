import pytest

import sync_grip_flow.data.lerobot_loader as loader
from sync_grip_flow.data.lerobot_loader import _normalize_dataset_repo_id


def test_normalize_dataset_repo_id_keeps_hf_repo_id():
    assert _normalize_dataset_repo_id("lerobot/example") == "lerobot/example"


def test_normalize_dataset_repo_id_rejects_missing_explicit_local_path():
    try:
        _normalize_dataset_repo_id("/tmp/missing_lerobot_dataset")
    except FileNotFoundError as exc:
        assert "default cache" in str(exc)
    else:
        raise AssertionError("Expected explicit local dataset path to be rejected.")


def test_import_lerobot_dataset_reports_missing_dependency(monkeypatch):
    def fake_import_module(module_name):
        raise ModuleNotFoundError(
            "No module named 'multiprocess'", name="multiprocess"
        )

    monkeypatch.setattr(loader, "import_module", fake_import_module)

    with pytest.raises(RuntimeError) as exc_info:
        loader._import_lerobot_dataset()

    message = str(exc_info.value)
    assert "multiprocess" in message
    assert "LeRobot is installed" in message
