"""The one display loop every video script shares.

It also collects the numbers the README quotes: average FPS, mean and 95th
percentile inference time, and per-class counts. The end-of-run summary is the
same whether the source was a webcam, a file or the synthetic scene.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from .config import Settings
from .detector import percentile
from .drawing import draw_detections
from .engine import Detection, DetectionEngine, FrameStats
from .hud import draw_help, draw_hud, draw_legend
from .video_io import VideoSource

log = logging.getLogger(__name__)

HELP_LINES = [
    "q / Esc  quit",
    "f        fullscreen",
    "m        mirror",
    "c        confidence labels",
    "l        legend",
    "s        screenshot",
    "h        hide help",
]

# A webcam drops the odd frame; only give up after this many failures in a row.
MAX_CONSECUTIVE_FAILURES = 5


@dataclass
class RunResult:
    """Outcome of one display run."""

    frames: int = 0
    seconds: float = 0.0
    avg_fps: float = 0.0
    mean_inference_ms: float = 0.0
    p95_inference_ms: float = 0.0
    per_class: dict[str, int] = field(default_factory=dict)
    peak_objects: int = 0
    screenshots: list[str] = field(default_factory=list)
    source: str = ""


class _Toggle:
    """An on/off flag seeded from config that the keyboard can flip mid-run."""

    def __init__(self, value: bool) -> None:
        self.value = value

    def flip(self) -> bool:
        self.value = not self.value
        return self.value


def annotate_frame(
    frame: np.ndarray,
    detections: list[Detection],
    class_names: dict[int, str],
    settings: Settings,
    stats: FrameStats,
    *,
    mirrored: bool = False,
    show_confidence: bool = True,
    show_legend_panel: bool = True,
    show_help: bool = False,
    show_stats: bool = True,
    source_label: str = "",
) -> np.ndarray:
    """Draw everything a viewer sees on one frame, in place.

    Split out from the loop so a single annotated frame can be produced for a
    screenshot or a test without opening a window.
    """
    display = settings.display
    draw_detections(
        frame,
        detections,
        class_names,
        thickness=display.box_thickness,
        font_scale=display.font_scale,
        show_confidence=show_confidence,
        mirrored=mirrored,
    )
    if show_legend_panel:
        draw_legend(frame, detections, class_names, font_scale=display.font_scale)
    if show_help:
        draw_help(frame, HELP_LINES, font_scale=display.font_scale)
    if show_stats:
        draw_hud(
            frame, stats, font_scale=display.font_scale,
            track=settings.performance.track, source=source_label or None,
        )
    return frame


def run_display(
    engine: DetectionEngine,
    source: VideoSource,
    settings: Settings,
    *,
    source_label: str = "camera",
    max_frames: int | None = None,
    save_screenshot: str | None = None,
    show_window: bool = True,
    on_frame=None,
    every: int = 1,
) -> RunResult:
    """Detect, annotate and show frames until the user quits or the source ends.

    ``on_frame`` receives every finished frame; it is called even without a
    window, so headless runs still produce a video or a still.
    """
    display = settings.display
    engine.load()
    names = engine.class_names

    mirror = _Toggle(display.mirror)
    show_conf = _Toggle(display.show_confidence)
    show_legend_toggle = _Toggle(display.show_legend)
    show_help_toggle = _Toggle(show_window)
    show_stats = _Toggle(display.show_stats)

    inference_times: list[float] = []
    class_counts: dict[str, int] = {}
    peak = 0
    frames_read = 0
    failures = 0
    screenshots: list[str] = []
    started = time.perf_counter()

    try:
        while True:
            frame = source.read()
            if frame is None:
                failures += 1
                if failures >= MAX_CONSECUTIVE_FAILURES:
                    log.warning("Source returned no frames %d times in a row; stopping.", failures)
                    break
                continue
            failures = 0

            if mirror.value:
                frame = cv2.flip(frame, 1)

            detections = engine.process_every(frame, every)
            stats = engine.last_stats
            if not stats.skipped:
                inference_times.append(stats.inference_ms)
            peak = max(peak, len(detections))
            for det in detections:
                class_counts[det.label] = class_counts.get(det.label, 0) + 1

            # While detecting, keep the HUD honest about the last real detection.
            stats = engine.last_stats
            annotate_frame(
                frame, detections, names, settings, stats,
                mirrored=mirror.value,
                show_confidence=show_conf.value,
                show_legend_panel=show_legend_toggle.value,
                show_help=show_help_toggle.value,
                show_stats=show_stats.value,
                source_label=source_label,
            )
            frames_read += 1

            if save_screenshot:
                write_image(save_screenshot, frame)
                screenshots.append(save_screenshot)
                save_screenshot = None

            if on_frame is not None:
                on_frame(frame)

            if show_window:
                cv2.imshow(display.window, frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                elif key == ord("f"):
                    toggle_fullscreen(display.window)
                elif key == ord("m"):
                    mirror.flip()
                elif key == ord("c"):
                    show_conf.flip()
                elif key == ord("l"):
                    show_legend_toggle.flip()
                elif key == ord("s"):
                    path = time.strftime("screenshot_%Y%m%d_%H%M%S.png")
                    write_image(path, frame)
                    screenshots.append(path)
                    log.info("Saved %s", path)
                elif key == ord("h"):
                    show_help_toggle.flip()
                # Closing the window must end the run, not leave a zombie loop.
                if cv2.getWindowProperty(display.window, cv2.WND_PROP_VISIBLE) < 1:
                    break

            if max_frames is not None and frames_read >= max_frames:
                break
    finally:
        source.release()
        if show_window:
            cv2.destroyAllWindows()
            cv2.waitKey(1)

    seconds = time.perf_counter() - started
    engine.finalize(seconds)
    return RunResult(
        frames=frames_read,
        seconds=seconds,
        avg_fps=frames_read / seconds if seconds > 0 else 0.0,
        mean_inference_ms=float(np.mean(inference_times)) if inference_times else 0.0,
        p95_inference_ms=percentile(inference_times, 95),
        per_class=dict(sorted(class_counts.items(), key=lambda kv: -kv[1])),
        peak_objects=peak,
        screenshots=screenshots,
        source=source_label,
    )


def write_image(path: str, frame: np.ndarray) -> None:
    """cv2.imwrite that raises instead of quietly failing."""
    if not cv2.imwrite(path, frame):
        raise RuntimeError(f"Could not write image to {path}")


def toggle_fullscreen(window: str) -> None:
    try:
        current = cv2.getWindowProperty(window, cv2.WND_PROP_FULLSCREEN)
        target = cv2.WINDOW_NORMAL if current == cv2.WINDOW_FULLSCREEN else cv2.WINDOW_FULLSCREEN
        cv2.setWindowProperty(window, cv2.WND_PROP_FULLSCREEN, target)
    except cv2.error:
        log.debug("Fullscreen is not available with this OpenCV build.")


def format_summary(result: RunResult) -> str:
    """Human-readable end-of-run block, shared by every script."""
    lines = [
        "",
        f"Source            {result.source}",
        f"Frames            {result.frames} in {result.seconds:.1f}s",
        f"Average FPS       {result.avg_fps:.1f}",
        f"Inference         {result.mean_inference_ms:.1f} ms mean, {result.p95_inference_ms:.1f} ms p95",
        f"Peak objects      {result.peak_objects}",
    ]
    if result.per_class:
        top = list(result.per_class.items())[:8]
        lines.append("Classes seen      " + ", ".join(f"{name} x{n}" for name, n in top))
    else:
        lines.append("Classes seen      none (point the camera at a person, cup, chair, phone...)")
    for shot in result.screenshots:
        lines.append(f"Screenshot        {shot}")
    return "\n".join(lines)
