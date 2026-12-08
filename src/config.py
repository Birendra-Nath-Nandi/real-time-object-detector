"""Typed access to config.json, with command-line overrides layered on top."""

from __future__ import annotations

import argparse
import copy
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.json"

# "auto" tries the real backends in the order video_io.BACKENDS lists them.
CAMERA_BACKENDS = ("auto", "msmf", "dshow", "any")


class ConfigError(Exception):
    """Raised when config.json is missing or malformed."""


def version_at_least(version: str, minimum: tuple[int, ...]) -> bool:
    """Compare a dotted version string against a tuple, ignoring suffixes.

    Library APIs move between minor releases (Ultralytics renamed `half` to
    `quantize` in 8.4), so the code asks instead of assuming. Suffixes such as
    `8.4.0rc1` are cut off before comparing.
    """
    head = version.split("+", 1)[0]
    parts: list[int] = []
    for chunk in head.split("."):
        digits = "".join(ch for ch in chunk if ch.isdigit())
        if not digits:
            break
        parts.append(int(digits))
    width = max(len(parts), len(minimum))
    padded = tuple(parts) + (0,) * (width - len(parts))
    wanted = tuple(minimum) + (0,) * (width - len(minimum))
    return padded >= wanted


def _section(raw: dict[str, Any], key: str, defaults: dict[str, Any]) -> dict[str, Any]:
    section = raw.get(key, {})
    if not isinstance(section, dict):
        raise ConfigError(f"config.json: \"{key}\" must be a JSON object.")
    unknown = set(section) - set(defaults)
    if unknown:
        raise ConfigError(
            f"config.json: unknown key(s) in \"{key}\": {sorted(unknown)}. "
            f"Known keys: {sorted(defaults)}."
        )
    merged = copy.deepcopy(defaults)
    merged.update(section)
    return merged


@dataclass
class ModelSettings:
    weights: str = "yolo26n.pt"
    confidence: float = 0.30
    iou: float = 0.45
    imgsz: int = 640
    max_detections: int = 40
    device: str = "auto"


@dataclass
class CameraSettings:
    index: int = 0
    backend: str = "auto"
    width: int = 1280
    height: int = 720
    fps: int = 30


@dataclass
class DisplaySettings:
    window: str = "Real-Time Object Detector"
    fullscreen: bool = False
    mirror: bool = True
    box_thickness: int = 2
    font_scale: float = 0.6
    show_confidence: bool = True
    show_fps: bool = True
    show_stats: bool = True
    show_legend: bool = True


@dataclass
# torch_threads: 0 leaves PyTorch alone. Measured on an i5-1235U, 8 and 10
# threads are indistinguishable (12.3 vs 12.4 FPS over repeated live runs), so
# this is a stability knob, not a speed lever.
class PerformanceSettings:
    track: bool = False
    tracker: str = "bytetrack.yaml"
    ema_smoothing: float = 0.0
    torch_threads: int = 10


@dataclass
class Settings:
    model: ModelSettings = field(default_factory=ModelSettings)
    camera: CameraSettings = field(default_factory=CameraSettings)
    display: DisplaySettings = field(default_factory=DisplaySettings)
    performance: PerformanceSettings = field(default_factory=PerformanceSettings)
    source_path: Path | None = None

    def validate(self) -> None:
        """Cheap sanity checks so a typo fails loudly instead of silently.

        Every problem is collected before raising: fixing a config one error at
        a time is a bad way to spend an afternoon.
        """
        problems: list[str] = []
        if not 0.0 < self.model.confidence < 1.0:
            problems.append("model.confidence must be between 0 and 1.")
        if not 0.0 < self.model.iou <= 1.0:
            problems.append("model.iou must be between 0 and 1.")
        if self.model.imgsz < 32 or self.model.imgsz % 32:
            problems.append("model.imgsz must be a positive multiple of 32 (e.g. 320, 480, 640).")
        if not 0.0 <= self.performance.ema_smoothing < 1.0:
            problems.append("performance.ema_smoothing must be in [0, 1).")
        if self.camera.backend not in CAMERA_BACKENDS:
            problems.append(f"camera.backend must be one of {', '.join(CAMERA_BACKENDS)}.")
        if self.model.device not in {"auto", "cpu", "cuda", "mps"} and not self.model.device.isdigit():
            problems.append("model.device must be auto, cpu, cuda, mps, or a GPU index.")
        if self.camera.width <= 0 or self.camera.height <= 0:
            problems.append("camera.width and camera.height must be positive.")
        if problems:
            raise ConfigError("config problems: " + " ".join(problems))


def load_settings(path: Path | str | None = None) -> Settings:
    """Load config.json into a Settings object.

    Called with no path, a missing file falls back to the built-in defaults, so
    a fresh clone still runs. Called with an explicit path (--config), a missing
    file is an error: the user named a file, and silently ignoring it would make
    the whole run unexplanable.
    """
    config_path = Path(path) if path else DEFAULT_CONFIG_PATH
    explicit = path is not None
    raw: dict[str, Any] = {}
    if not config_path.exists():
        if explicit:
            raise ConfigError(f"Config file not found: {config_path}")
    else:
        try:
            raw = json.loads(config_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ConfigError(f"{config_path} is not valid JSON: {exc}") from exc
        if not isinstance(raw, dict):
            raise ConfigError(f"{config_path} must contain a JSON object.")

    allowed_top = {"model", "camera", "display", "performance"}
    unknown = set(raw) - allowed_top
    if unknown:
        raise ConfigError(f"config.json: unknown top-level key(s): {sorted(unknown)}")

    settings = Settings(
        model=ModelSettings(**_section(raw, "model", vars(ModelSettings()))),
        camera=CameraSettings(**_section(raw, "camera", vars(CameraSettings()))),
        display=DisplaySettings(**_section(raw, "display", vars(DisplaySettings()))),
        performance=PerformanceSettings(**_section(raw, "performance", vars(PerformanceSettings()))),
        source_path=config_path if config_path.exists() else None,
    )
    settings.validate()
    return settings


def apply_overrides(settings: Settings, args: argparse.Namespace) -> Settings:
    """Merge parsed CLI flags (None = not given) into the settings object."""
    for section in (settings.model, settings.camera, settings.display, settings.performance):
        for key in vars(section):
            value = getattr(args, key, None)
            if value is not None:
                setattr(section, key, value)
    settings.validate()
    return settings


def add_common_arguments(parser: argparse.ArgumentParser) -> None:
    """Flags shared by every script that loads a model."""
    parser.add_argument("--config", type=Path, default=None, help="Path to config.json (default: project root).")
    parser.add_argument("--weights", help="Weights file or model name, e.g. yolo26n.pt or yolo11s.pt.")
    parser.add_argument("--conf", type=float, dest="confidence", help="Confidence threshold, 0-1.")
    parser.add_argument("--iou", type=float, help="NMS IoU threshold, 0-1.")
    parser.add_argument("--imgsz", type=int, help="Inference resolution (multiple of 32).")
    parser.add_argument("--device", help="auto, cpu, cuda, mps, or a GPU index.")
    parser.add_argument("--threads", type=int, dest="torch_threads", help="PyTorch CPU threads (0 = all cores).")
