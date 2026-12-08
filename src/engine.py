"""Detection engine: one call per frame, plus FPS metering and optional tracking.

The engine owns everything stateful about a video run - the EMA smoother for
jittery boxes, the frame-rate meter and the per-class counts - so each script
stays a simple capture/detect/display loop and every script reports the same
numbers.
"""

from __future__ import annotations

import time
from collections import Counter, deque
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from .config import Settings
from .detector import Detector


@dataclass(frozen=True)
class Detection:
    """One detected object in image coordinates."""

    box: tuple[int, int, int, int]
    confidence: float
    class_id: int
    label: str
    track_id: int | None = None

    @property
    def center(self) -> tuple[int, int]:
        x1, y1, x2, y2 = self.box
        return (x1 + x2) // 2, (y1 + y2) // 2


@dataclass
class FrameStats:
    """Timing and counts for the most recent frame."""

    fps: float = 0.0
    inference_ms: float = 0.0
    count: int = 0
    frame_index: int = 0
    skipped: bool = False  # frame reused the previous detections (--every N)


@dataclass
class EngineStats:
    """Summary of a whole run, used by the CLI summary and the tests."""

    frames: int = 0
    seconds: float = 0.0
    fps: float = 0.0
    mean_inference_ms: float = 0.0
    per_class: Counter = field(default_factory=Counter)

    @property
    def objects_seen(self) -> int:
        return sum(self.per_class.values())


class _FpsMeter:
    """Sliding-window FPS over the last N frame timestamps.

    A single-frame delta is far too noisy to show on screen; a ~1 s window is
    stable enough to read yet still reacts quickly to a stall.
    """

    def __init__(self, window: int = 30) -> None:
        self._times: deque[float] = deque(maxlen=window)

    def tick(self) -> float:
        now = time.perf_counter()
        self._times.append(now)
        if len(self._times) < 2:
            return 0.0
        span = self._times[-1] - self._times[0]
        return (len(self._times) - 1) / span if span > 0 else 0.0

    def reset(self) -> None:
        self._times.clear()


class DetectionEngine:
    """Runs detection frame by frame and keeps the numbers the UI needs."""

    def __init__(self, settings: Settings, detector: Detector | None = None) -> None:
        self.settings = settings
        self.detector = detector or Detector(settings.model)
        self.detector.set_threads(settings.performance.torch_threads)
        self._names: dict[int, str] = self.detector.class_names()
        self._fps = _FpsMeter()
        self._smoother = _EmaBoxes(settings.performance.ema_smoothing)
        self.stats = EngineStats()
        self.last_stats = FrameStats()
        self._infer_times: list[float] = []
        self._last_detections: list[Detection] = []

    def process_every(self, frame: np.ndarray, every: int, *, track: bool | None = None) -> list[Detection]:
        """Run the model on every ``every``-th frame and reuse boxes in between.

        On a CPU-only laptop inference is the entire frame budget, so a smooth
        camera feed usually means detecting less often. The trade is exact:
        between detections the boxes stay where they were for up to
        ``every - 1`` frames, which is fine for a mainly static scene and
        visible as lag when the camera or the subject moves fast.
        """
        if max(1, every) == 1 or self.stats.frames % max(1, every) == 0:
            self._last_detections = self.process(frame, track=track)
            return self._last_detections
        # Skipped frame: still advance the clock so FPS and counts stay honest.
        self.last_stats = FrameStats(
            fps=self._fps.tick(),
            inference_ms=0.0,
            skipped=True,
            count=len(self._last_detections),
            frame_index=self.stats.frames,
        )
        self.stats.frames += 1
        return self._last_detections

    def load(self) -> "DetectionEngine":
        """Load weights and warm up, so the first displayed frame is honest."""
        self.detector.load()
        self._names = self.detector.class_names()
        self.detector.warm_up()
        self._fps.reset()
        return self

    @property
    def class_names(self) -> dict[int, str]:
        return self._names

    # ------------------------------------------------------------- per frame
    def process(self, frame: np.ndarray, *, track: bool | None = None) -> list[Detection]:
        """Detect objects in ``frame`` (BGR) and return them as Detections."""
        started = time.perf_counter()
        want_track = self.settings.performance.track if track is None else track
        raw = self.detector.predict(frame, track=want_track, tracker=self.settings.performance.tracker)
        elapsed_ms = (time.perf_counter() - started) * 1000.0

        detections: list[Detection] = []
        for item in raw:
            box = self._smoother.update(item["id"], item["box"])
            detections.append(
                Detection(
                    box=box,
                    confidence=item["conf"],
                    class_id=item["cls"],
                    label=self._names.get(item["cls"], str(item["cls"])),
                    track_id=item["id"],
                )
            )

        self.last_stats = FrameStats(
            fps=self._fps.tick(),
            inference_ms=elapsed_ms,
            count=len(detections),
            frame_index=self.stats.frames,
        )
        self.stats.frames += 1
        self._infer_times.append(elapsed_ms)
        self._last_detections = detections
        for det in detections:
            self.stats.per_class[det.label] += 1
        return detections

    def finalize(self, seconds: float | None = None) -> EngineStats:
        """Close out a run and return the summary."""
        stats = self.stats
        if seconds is None:
            seconds = 0.0
        stats.seconds = seconds
        stats.fps = stats.frames / seconds if seconds > 0 else 0.0
        stats.mean_inference_ms = float(np.mean(self._infer_times)) if self._infer_times else 0.0
        return stats


class _EmaBoxes:
    """Optional exponential smoothing of boxes across frames.

    Detection boxes flicker by a pixel or two each frame even for static
    objects. With tracking on, a track id gives a stable key to blend against;
    without it the smoother is a no-op, because matching untracked boxes by
    index would smear one object onto another.
    """

    def __init__(self, alpha: float) -> None:
        # alpha is the weight of the NEW box, so 1.0 = no smoothing.
        self.alpha = min(1.0, max(0.05, 1.0 - alpha)) if alpha > 0 else 1.0
        self._state: dict[int, np.ndarray] = {}

    def update(self, track_id: int | None, box: Sequence[int]) -> tuple[int, int, int, int]:
        if self.alpha >= 1.0 or track_id is None:
            return (int(box[0]), int(box[1]), int(box[2]), int(box[3]))
        current = np.asarray(box, dtype=np.float32)
        previous = self._state.get(track_id)
        blended = current if previous is None else self.alpha * current + (1.0 - self.alpha) * previous
        self._state[track_id] = blended
        return tuple(int(round(v)) for v in blended)  # type: ignore[return-value]
