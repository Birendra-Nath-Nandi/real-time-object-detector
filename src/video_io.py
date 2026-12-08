"""Video sources: webcam, video file, and a synthetic demo source.

Every source exposes the same three things - ``read() -> frame | None``,
``release()`` and ``fps`` - so the display loop does not care where frames come
from. The synthetic source matters more than it looks: it lets the whole
pipeline, the tests and a screen recording run on a machine with no camera.
"""

from __future__ import annotations

import logging
import time
from typing import Protocol

import cv2
import numpy as np

from .config import CameraSettings

log = logging.getLogger(__name__)

# Windows camera backends, tried in this order by "auto":
#
#   msmf   - Media Foundation. Measured on this machine: 30 fps at 1280x720.
#   dshow  - DirectShow. Opens stubborn USB cameras that MSMF refuses, but
#            here it caps capture at 15 fps, so it is only the fallback.
#   any    - plain cv2.VideoCapture(index), whatever OpenCV picks.
BACKENDS: dict[str, int | None] = {
    "msmf": cv2.CAP_MSMF,
    "dshow": cv2.CAP_DSHOW,
    "any": None,
}


class VideoSource(Protocol):
    fps: float
    def read(self) -> np.ndarray | None: ...
    def release(self) -> None: ...


class CameraSource:
    """A webcam, with the Windows-specific details handled once here.

    Three things matter on real hardware, and each cost a measured round trip:

    1. Backend. DirectShow opens USB webcams most reliably; Media Foundation is
       the fallback. ``auto`` tries them in order.
    2. Resolution. The camera is asked for a size, and the size it actually
       delivers is read back after warm-up - and logged only when it differs,
       so an ignored request is visible instead of silently upscaled later.
    3. Warm-up. The first frames after opening are often black or empty, so a
       handful are read and discarded before the first real frame is shown.
    """

    WARMUP_FRAMES = 10

    def __init__(self, settings: CameraSettings) -> None:
        self.settings = settings
        self.capture: cv2.VideoCapture | None = None
        self.backend_name = ""
        self.fps = float(settings.fps)
        self.actual_size: tuple[int, int] = (0, 0)

    def open(self) -> "CameraSource":
        order = list(BACKENDS) if self.settings.backend == "auto" else [self.settings.backend]
        failures: list[str] = []
        for name in order:
            flag = BACKENDS.get(name)
            cap = cv2.VideoCapture(self.settings.index) if flag is None else cv2.VideoCapture(self.settings.index, flag)
            if not cap.isOpened():
                cap.release()
                failures.append(f"{name}: could not open camera {self.settings.index}")
                continue
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.settings.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.settings.height)
            cap.set(cv2.CAP_PROP_FPS, self.settings.fps)
            for _ in range(self.WARMUP_FRAMES):
                cap.read()
            ok, frame = cap.read()
            if not ok or frame is None or not frame.size:
                cap.release()
                failures.append(f"{name}: camera opened but returned no frames")
                continue
            self.capture = cap  # type: ignore[assignment]
            self.backend_name = name
            self.fps = cap.get(cv2.CAP_PROP_FPS) or float(self.settings.fps)
            self.actual_size = (frame.shape[1], frame.shape[0])
            log.info("Camera %d open via %s at %dx%d", self.settings.index, name, *self.actual_size)
            requested = (self.settings.width, self.settings.height)
            if self.actual_size != requested:
                log.warning(
                    "Camera ignored the requested %dx%d; showing %dx%d.", *requested, *self.actual_size
                )
            return self
        raise RuntimeError(
            f"Could not read from camera {self.settings.index}.\n"
            "  - Close any app already using the camera (Teams, Zoom, OBS, browser tabs).\n"
            "  - Check Windows Settings > Privacy & security > Camera allows desktop apps.\n"
            "  - Try another index (--camera 1) or run: python -m src.camera_check\n"
            "Details: " + "; ".join(failures)
        )

    def read(self) -> np.ndarray | None:
        if self.capture is None:
            return None
        ok, frame = self.capture.read()
        return frame if ok and frame is not None and frame.size else None

    def release(self) -> None:
        if self.capture is not None:
            self.capture.release()
            self.capture = None

class FileSource:
    """A video file, played back at its own frame rate.

    A file is paced so that the FPS on screen means "what the detector
    sustains", not "how fast the disk reads".
    """

    def __init__(self, path: str, loop: bool = False) -> None:
        self.path = path
        self.loop = loop
        self.capture = cv2.VideoCapture(path)
        if not self.capture.isOpened():
            raise RuntimeError(f"Could not open video file: {path}")
        self.fps = self.capture.get(cv2.CAP_PROP_FPS) or 30.0
        self._frame_period = 1.0 / self.fps if self.fps > 0 else 1.0 / 30.0
        self._next_due = time.perf_counter()

    def read(self) -> np.ndarray | None:
        ok, frame = self.capture.read()
        if not ok or frame is None:
            if not self.loop:
                return None
            self.capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self.capture.read()
            if not ok or frame is None:
                return None
        # Sleep just enough to hold a fixed playback rate without drifting.
        self._next_due += self._frame_period
        delay = self._next_due - time.perf_counter()
        if delay > 0:
            time.sleep(delay)
        else:
            self._next_due = time.perf_counter()
        return frame

    def release(self) -> None:
        self.capture.release()


# Where the synthetic "cups" sit: (vertical position, drift speed, colour)
SYNTHETIC_OBJECTS = [
    (0.30, 0.09, (90, 190, 250)),
    (0.52, -0.06, (220, 120, 120)),
    (0.74, 0.12, (150, 220, 140)),
]


class SyntheticSource:
    """Coloured shapes on a dark scene, at a fixed rate.

    Shapes do not produce COCO detections by themselves; the demo passes
    ground-truth boxes straight through so the overlay, HUD, legend and FPS can
    be exercised (and screenshotted) without a model or a working camera.
    """

    def __init__(self, width: int = 1280, height: int = 720, fps: float = 30.0, start: float = 0.0) -> None:
        self.width, self.height, self.fps = width, height, fps
        self._period = 1.0 / fps
        self._next_due = time.perf_counter()
        self._t = start
        self._background = _studio_background(width, height)

    def _shapes(self) -> list[tuple[int, int, int, int, tuple[int, int, int]]]:
        """(x1, y1, x2, y2, colour) for each shape, for the current instant."""
        half_w, half_h = self.width // 34, self.height // 12
        shapes = []
        for i, (y, speed, colour) in enumerate(SYNTHETIC_OBJECTS):
            cx = int((0.5 + 0.35 * np.sin(self._t * speed * 6.283 + i)) * self.width)
            cy = int(y * self.height)
            shapes.append((cx - half_w, cy - half_h, cx + half_w, cy + half_h, colour))
        return shapes

    def read(self) -> np.ndarray | None:
        self._t += self._period
        frame = self._background.copy()
        for x1, y1, x2, y2, colour in self._shapes():
            cv2.rectangle(frame, (x1, y1), (x2, y2), colour, -1)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (30, 30, 30), 2)

        # Deliberately not paced to `fps`: the FPS this run reports must be the
        # speed the pipeline actually reaches, not the sleep this class chose.
        return frame

    def detections(self) -> list[dict]:
        """The shapes as raw detection dicts, matching what ``read()`` just drew.

        "Sprites" rather than bottles: a person, cup or chair is exactly what a
        real model should NOT find in a synthetic scene, so labelling a box
        "cup" would teach the wrong thing.
        """
        return [
            {"box": [x1, y1, x2, y2], "conf": 0.95 - 0.05 * i, "cls": 0, "id": None, "label": "sprite"}
            for i, (x1, y1, x2, y2, _) in enumerate(self._shapes())
        ]

    def release(self) -> None:
        pass


def _studio_background(width: int, height: int) -> np.ndarray:
    """A soft vertical gradient so overlay text is visible against it."""
    # Neutral greys (BGR), not brown: the demo must not look like a tinted frame.
    top, bottom = np.array([82, 80, 78], np.float32), np.array([26, 26, 28], np.float32)
    ramp = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    column = (top * (1 - ramp) + bottom * ramp).astype(np.uint8)
    frame = np.repeat(column[:, None, :], width, axis=1)
    # One soft light pool, so shapes and labels sit on both a light and a dark area.
    cv2.circle(frame, (int(width * 0.78), int(height * 0.22)), int(min(width, height) * 0.34), (110, 112, 116), -1, cv2.LINE_AA)
    return cv2.GaussianBlur(frame, (0, 0), 40)


def open_source(
    *,
    camera: CameraSettings,
    video: str | None = None,
    synthetic: bool = False,
    loop: bool = False,
) -> VideoSource:
    """Pick a source: video file beats synthetic beats camera."""
    if video:
        return FileSource(video, loop=loop)
    if synthetic:
        return SyntheticSource()
    return CameraSource(camera).open()