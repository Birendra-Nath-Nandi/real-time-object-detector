"""Real-time detection on a webcam, a video file, or a synthetic scene.

    python -m src.demo                          # webcam, live window
    python -m src.demo --synthetic --record     # no camera needed
    python -m src.demo --video clip.mp4 --save out.mp4
    python -m src.demo --max-frames 300 --screenshot demo.png
    python -m src.demo --video clip.mp4 --no-window --max-frames 60

Keys while the window is open are listed by h in the overlay: q quit,
f fullscreen, m mirror, c confidence labels, l legend, s screenshot, h help.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import cv2

from .config import add_common_arguments, apply_overrides, load_settings
from .engine import Detection, DetectionEngine, FrameStats
from .logging_setup import setup_logging
from .ui import format_summary, run_display
from .video_io import FileSource, SyntheticSource, open_source

log = logging.getLogger(__name__)


class GroundTruthEngine:
    """Engine stand-in that reports the synthetic scene shapes instead of running a model.

    Lets the whole pipeline (colours, chips, HUD, FPS meter, window, recording)
    run with no model and no camera. It implements exactly the two methods the
    display loop touches - ``load``, ``process_every``, ``last_stats`` and
    ``finalize`` - rather than inheriting a real detector it would never use.
    """

    def __init__(self, names: dict[int, str], source: SyntheticSource) -> None:
        self.class_names = names
        self._source = source
        self.last_stats = FrameStats()

    def load(self) -> "GroundTruthEngine":
        return self

    def process_every(self, frame, every: int = 1, *, track: bool | None = None) -> list[Detection]:
        items = self._source.detections()
        self.last_stats = FrameStats(fps=0.0, inference_ms=0.0, count=len(items))
        return [
            Detection(box=tuple(item["box"]), confidence=item["conf"], class_id=item["cls"], label=item["label"])
            for item in items
        ]

    def finalize(self, seconds: float | None = None) -> None:
        """Nothing to summarise: the shapes are known, so they measure nothing."""
        return None


class Recorder:
    """Writes every finished frame to an .mp4, so the file matches the screen."""

    def __init__(self, path: Path, fps: float, size: tuple[int, int]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.frames = 0
        self.writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), max(5.0, fps), size)
        if not self.writer.isOpened():
            raise RuntimeError(f"Could not open a video writer for {path}")

    def __call__(self, frame) -> None:
        self.writer.write(frame)
        self.frames += 1

    def release(self) -> None:
        self.writer.release()


class _PrefixedSource:
    """Replays one already-read frame, then continues with the real source.

    The recorder needs the frame size before the loop starts, and the only honest
    way to learn it is to read one frame - which then has to be shown, not lost.
    """

    def __init__(self, first, source) -> None:
        self._first = first
        self._source = source
        self.fps = getattr(source, "fps", 30.0)

    def read(self):
        if self._first is not None:
            frame, self._first = self._first, None
            return frame
        return self._source.read()

    def release(self) -> None:
        self._source.release()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.demo",
        description="Real-time object detection (YOLO + OpenCV).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "examples:\n"
            "  python -m src.demo                          webcam\n"
            "  python -m src.demo --synthetic --record     no camera needed\n"
            "  python -m src.demo --video clip.mp4 --save out.mp4\n"
        ),
    )
    add_common_arguments(parser)
    source = parser.add_argument_group("source")
    source.add_argument("--camera", type=int, dest="index", help="Webcam index (default from config).")
    source.add_argument("--camera-backend", dest="backend", help="auto, dshow, msmf, any.")
    source.add_argument("--width", type=int, help="Requested capture width.")
    source.add_argument("--height", type=int, help="Requested capture height.")
    source.add_argument("--video", help="Use a video file instead of the camera.")
    source.add_argument("--loop", action="store_true", help="Loop the video file.")
    source.add_argument("--synthetic", action="store_true", help="Simulated scene; no camera needed.")
    source.add_argument("--synthetic-model", action="store_true",
                        help="Run the real model on the synthetic scene too.")

    output = parser.add_argument_group("output")
    output.add_argument("--record", nargs="?", const="output/demo.mp4", default=None,
                        help="Record the annotated run to mp4 (default: output/demo.mp4).")
    output.add_argument("--save", default=None, help="Explicit path for the recording.")
    output.add_argument("--screenshot", default=None, help="Save one annotated PNG from the run.")
    output.add_argument("--max-frames", type=int, default=None, help="Stop after N frames.")
    output.add_argument("--every", type=int, default=1,
                        help="Run detection every Nth frame and reuse the last boxes in between"
                        " (default: 1). Full-frame inference sustains ~14 fps on this machine, so"
                        " the feed cannot look faster than that; --every 2 halves the CPU load and"
                        " boxes lag by up to one frame.")
    output.add_argument("--no-window", action="store_true",
                        help="Run without a window (defaults to 300 frames).")

    tracking = parser.add_argument_group("tracking and display")
    tracking.add_argument("--track", action="store_true", default=None, help="Enable ByteTrack ids.")
    tracking.add_argument("--smooth", type=float, dest="ema_smoothing", default=None,
                          help="Box smoothing 0-0.9 for tracked objects (0.5 = steady).")
    tracking.add_argument("--no-mirror", action="store_false", dest="mirror", default=None,
                          help="Do not flip the image (better for video files).")
    tracking.add_argument("--no-legend", action="store_false", dest="show_legend", default=None)
    tracking.add_argument("--verbose", action="store_true", help="Debug logging.")
    return parser


def main(argv: list[str] | None = None) -> int:
    # argparse exits with code 2 on an unknown flag; our own errors should use
    # the same code so a caller can tell them apart from a failed run.
    try:
        args = build_parser().parse_args(argv)
    except SystemExit as exc:
        return int(exc.code or 0)
    setup_logging(args.verbose)
    if args.every < 1:
        log.error("--every must be 1 or more.")
        return 2
    settings = apply_overrides(load_settings(args.config), args)

    if args.no_window and args.max_frames is None:
        args.max_frames = 300
    record_path = args.save or args.record

    # ---- source
    try:
        source = open_source(camera=settings.camera, video=args.video, synthetic=args.synthetic, loop=args.loop)
    except RuntimeError as exc:
        log.error("%s", exc)
        return 1
    if args.video:
        label = f"video {Path(args.video).name}"
    elif args.synthetic:
        label = "synthetic scene"
    else:
        label = f"camera {settings.camera.index}"

    # ---- engine
    use_model = not (args.synthetic and not args.synthetic_model)
    try:
        if use_model:
            engine = DetectionEngine(settings).load()
        else:
            engine = GroundTruthEngine({0: "sprite"}, source)  # type: ignore[arg-type]
            label += " (known boxes)"
            log.info("Synthetic mode: drawing the scene known boxes; no model download needed.")
    except RuntimeError as exc:
        log.error("%s", exc)
        return 1

    # ---- recording
    recorder = None
    if record_path:
        first = source.read()
        if first is None:
            log.error("Source produced no frames; nothing to record.")
            return 1
        recorder = Recorder(Path(record_path), getattr(source, "fps", 30.0), (first.shape[1], first.shape[0]))
        source = _PrefixedSource(first, source)
        log.info("Recording to %s", record_path)

    try:
        result = run_display(
            engine,
            source,
            settings,
            source_label=label,
            max_frames=args.max_frames,
            save_screenshot=args.screenshot,
            show_window=not args.no_window,
            on_frame=recorder,
            every=args.every,
        )
    except KeyboardInterrupt:
        log.info("Interrupted.")
        return 130
    finally:
        if recorder is not None:
            recorder.release()
            log.info("Saved %d frames to %s", recorder.frames, record_path)

    print(format_summary(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())