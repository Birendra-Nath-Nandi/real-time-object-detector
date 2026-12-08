"""Thin, CPU-friendly wrapper around an Ultralytics YOLO model.

The rest of the project never talks to Ultralytics directly: this wrapper
resolves model names, picks a device, applies the settings that actually matter
on a CPU-only laptop, and normalises the raw result into plain lists.
"""

from __future__ import annotations

import logging
import os
import time
from typing import Any, Sequence

import numpy as np

from .config import PROJECT_ROOT, ConfigError, ModelSettings

log = logging.getLogger(__name__)

# Model names without a directory part, such as "yolo26n.pt", are downloaded by
# Ultralytics on first use. Pointing the cache at the project keeps weights next
# to the code instead of inside a hidden home directory.
os.environ.setdefault("YOLO_CONFIG_DIR", str(PROJECT_ROOT / ".cache" / "ultralytics"))


def resolve_weights(weights: str) -> str:
    """Turn a config value into something ``YOLO()`` accepts.

    - a path that exists in the project: used as-is
    - a bare name such as ``yolo26n.pt``: left alone, Ultralytics downloads it
    - an absolute path that does not exist: surfaced by Ultralytics with a
      clear error rather than silently substituted
    """
    candidate = PROJECT_ROOT / weights
    if candidate.exists():
        return str(candidate)
    if "/" not in weights and "\\" not in weights and not os.path.isabs(weights):
        log.debug("Weights %r not found locally; Ultralytics will fetch it.", weights)
    return weights


def half_precision_key(device: str) -> dict[str, Any]:
    """The fp16 flag for this Ultralytics version, or nothing when fp32 is right.

    fp16 is a large speed-up on a GPU and meaningless (or harmful) on CPU and
    Apple Silicon. Ultralytics < 8.4 spelled the flag `half=True`; 8.4 replaced
    it with `quantize=16` and warns on every call that still passes `half`.
    """
    if device in {"cpu", "mps"}:
        return {}
    import ultralytics

    from .config import version_at_least

    if version_at_least(ultralytics.__version__, (8, 4)):
        return {"quantize": 16}
    return {"half": True}


def resolve_device(requested: str) -> str:
    """Map config.device to a concrete Ultralytics device string."""
    import torch

    if requested not in {"auto", "cpu", "cuda", "mps"} and not requested.isdigit():
        raise ConfigError(f"model.device must be auto, cpu, cuda, mps or a GPU index, got {requested!r}")
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "0"
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"


class Detector:
    """Loads a YOLO model once and runs single-frame inference on it."""

    def __init__(self, settings: ModelSettings) -> None:
        self.settings = settings
        self.weights = resolve_weights(settings.weights)
        self.device = resolve_device(settings.device)
        self.names: dict[int, str] = {}
        self._model: Any = None
        self._warm = False
        self._last_speed: dict[str, float] = {}
        self._threads = 0
        self._predict_kwargs: dict[str, Any] = {}

    # ------------------------------------------------------------------ setup
    def set_threads(self, threads: int) -> None:
        """PyTorch CPU thread count; 0 means leave PyTorch's default alone."""
        self._threads = max(0, int(threads))

    def load(self) -> "Detector":
        """Import Ultralytics, tune threading, and load the weights (once)."""
        if self._model is not None:
            return self

        import torch
        from ultralytics import YOLO

        if self._threads > 0:
            torch.set_num_threads(self._threads)
        log.info("PyTorch using %d CPU thread(s); device=%s", torch.get_num_threads(), self.device)

        self._predict_kwargs = {
            "imgsz": self.settings.imgsz,
            "conf": self.settings.confidence,
            "iou": self.settings.iou,
            "max_det": self.settings.max_detections,
            "device": self.device,
            "verbose": False,
            **half_precision_key(self.device),
        }

        log.info("Loading model %s ...", self.weights)
        started = time.perf_counter()
        try:
            self._model = YOLO(self.weights)
        except Exception as exc:  # noqa: BLE001 - re-raised with context
            raise RuntimeError(
                f"Could not load model {self.weights!r}: {exc}\n"
                "Check the name (e.g. yolo26n.pt, yolo11n.pt) and your internet connection, or"
                " drop the .pt file into the project folder and point model.weights at it."
            ) from exc
        self.names = {int(k): str(v) for k, v in self._model.names.items()}
        log.info("Model ready in %.2fs - %d classes", time.perf_counter() - started, len(self.names))
        self._warm = False
        return self

    @property
    def warm(self) -> bool:
        return self._warm

    def warm_up(self, frames: int = 3) -> None:
        """Run a few dummy frames so the first real frame is not slow.

        The first inference pays for lazy kernel compilation; without this the
        first displayed frame would show a stutter and a bogus FPS.
        """
        if self._model is None:
            raise RuntimeError("Detector.load() must be called before warm_up().")
        if self._warm:
            return
        size = int(self.settings.imgsz)
        dummy = np.zeros((size, size, 3), dtype=np.uint8)
        for _ in range(frames):
            self._model.predict(dummy, **self._predict_kwargs)
        self._warm = True

    # -------------------------------------------------------------- inference
    def predict(
        self, frame: np.ndarray, track: bool = False, tracker: str = "bytetrack.yaml"
    ) -> list[dict[str, Any]]:
        """Detect (or track) in one BGR frame.

        Returns a list of ``{"box": [x1, y1, x2, y2], "conf": float, "cls": int,
        "id": int | None}``. Boxes are integers clipped to the frame.
        """
        if self._model is None:
            raise RuntimeError("Detector.load() must be called before predict().")

        kwargs = self._predict_kwargs
        if track:
            result = self._model.track(frame, persist=True, tracker=tracker, **kwargs)[0]
        else:
            result = self._model.predict(frame, **kwargs)[0]

        boxes = result.boxes
        detections: list[dict[str, Any]] = []
        if boxes is not None and len(boxes):
            h, w = frame.shape[:2]
            xyxy = boxes.xyxy.cpu().numpy()
            confs = boxes.conf.cpu().numpy()
            classes = boxes.cls.cpu().numpy().astype(int)
            ids = boxes.id.cpu().numpy().astype(int) if boxes.id is not None else None
            for i in range(len(boxes)):
                x1, y1, x2, y2 = xyxy[i]
                detections.append({
                    "box": [
                        int(np.clip(round(x1), 0, w - 1)),
                        int(np.clip(round(y1), 0, h - 1)),
                        int(np.clip(round(x2), 0, w - 1)),
                        int(np.clip(round(y2), 0, h - 1)),
                    ],
                    "conf": float(confs[i]),
                    "cls": int(classes[i]),
                    "id": int(ids[i]) if ids is not None else None,
                })
        speed = getattr(result, "speed", None)
        self._last_speed = dict(speed) if speed else {}
        return detections

    @property
    def last_speed(self) -> dict[str, float]:
        """Per-stage timings from the last call (preprocess/inference/postprocess ms)."""
        return self._last_speed

    def class_names(self) -> dict[int, str]:
        return self.names

    def benchmark(self, frame: np.ndarray, runs: int = 20) -> dict[str, float]:
        """Time steady-state inference on one frame. Returns mean ms per stage."""
        self.load()
        self.warm_up()

        totals = {"preprocess": 0.0, "inference": 0.0, "postprocess": 0.0}
        wall: list[float] = []
        for _ in range(runs):
            t0 = time.perf_counter()
            self.predict(frame)
            wall.append((time.perf_counter() - t0) * 1000.0)
            for key in totals:
                totals[key] += self.last_speed.get(key, 0.0)
        stats = {key: value / runs for key, value in totals.items()}
        stats["wall_ms"] = sum(wall) / len(wall)
        stats["wall_ms_p95"] = percentile(wall, 95)
        stats["fps"] = 1000.0 / stats["wall_ms"] if stats["wall_ms"] else 0.0
        return stats


def percentile(values: Sequence[float], pct: float) -> float:
    """Simple nearest-rank percentile (no numpy dependency needed at import)."""
    if not values:
        return 0.0
    ordered = sorted(values)
    k = max(0, min(len(ordered) - 1, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return ordered[k]
