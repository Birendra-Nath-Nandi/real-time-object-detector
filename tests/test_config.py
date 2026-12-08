"""config.json is the user-facing surface, so bad values must fail loudly."""

import json

import pytest

from src.config import ConfigError, load_settings, version_at_least


def write(tmp_path, data):
    path = tmp_path / "config.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_shipped_config_loads(project_root):
    settings = load_settings(project_root / "config.json")
    assert settings.model.weights.endswith(".pt")
    assert 0 < settings.model.confidence < 1
    assert settings.camera.backend in {"auto", "msmf", "dshow", "any"}


def test_missing_file_raises_with_a_usable_message(tmp_path):
    with pytest.raises(ConfigError) as err:
        load_settings(tmp_path / "nope.json")
    assert "config" in str(err.value).lower()


def test_bad_json_raises(tmp_path):
    path = tmp_path / "config.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_settings(path)


def test_unknown_key_is_rejected(tmp_path):
    data = json.loads((__import__("pathlib").Path(__file__).parent.parent / "config.json").read_text())
    data["model"]["confidance"] = 0.5  # typo
    with pytest.raises(ConfigError) as err:
        load_settings(write(tmp_path, data))
    assert "confidance" in str(err.value)


@pytest.mark.parametrize("section,key,value", [
    ("model", "confidence", 1.5),
    ("model", "confidence", 0.0),
    ("model", "iou", 0.0),
    ("model", "imgsz", 600),      # not a multiple of 32
    ("camera", "backend", "v4l2"),
    ("performance", "ema_smoothing", 1.0),
])
def test_invalid_values_are_rejected(tmp_path, project_root, section, key, value):
    data = json.loads((project_root / "config.json").read_text())
    data[section][key] = value
    with pytest.raises(ConfigError):
        load_settings(write(tmp_path, data))


def test_validate_reports_every_problem_at_once(tmp_path, project_root):
    data = json.loads((project_root / "config.json").read_text())
    data["model"]["confidence"] = 2.0
    data["camera"]["backend"] = "v4l2"
    with pytest.raises(ConfigError) as err:
        load_settings(write(tmp_path, data))
    message = str(err.value)
    assert "confidence" in message and "backend" in message


@pytest.mark.parametrize("version,minimum,expected", [
    ("8.4.0", (8, 4), True),
    ("8.3.207", (8, 4), False),
    ("8.4.0rc1", (8, 4), True),
    ("10.0.1", (8, 4), True),
])
def test_version_at_least(version, minimum, expected):
    assert version_at_least(version, minimum) is expected
