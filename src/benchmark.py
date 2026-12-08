"""Measure where the time goes on THIS machine, at several resolutions.

    python -m src.benchmark                   # 640, 480 and 320 on a real photo
    python -m src.benchmark --sizes 640 --runs 60
    python -m src.benchmark --models yolo26n.pt yolov8n.pt

Every number comes from timed frames after warm-up, on one fixed photo, plus a
sustained-fps column measured over a wall-clock window. The README quotes this
table, so it must be reproducible with one command.
"""

from __future__ import annotations

import argparse
import logging
import platform
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from .config import PROJECT_ROOT, ModelSettings, add_common_arguments, apply_overrides, load_settings
from .detector import Detector
from .logging_setup import setup_logging

log = logging.getLogger(__name__)

SAMPLE = PROJECT_ROOT / "samples" / "sample_scene.png"


def sample_frame(width: int = 1280) -> np.ndarray:
    """A real photo if one is bundled, otherwise structured noise.

    A blank frame lets the network skip every box in post-processing and
    flatters the result: measured here, 640x640 zeros took ~89 ms against
    ~72 ms for this photo. Realistic content keeps the number honest.
    """
    if SAMPLE.exists():
        frame = cv2.imread(str(SAMPLE))
        if frame is not None:
            return cv2.resize(frame, (width, int(width * frame.shape[0] / frame.shape[1])))
    rng = np.random.default_rng(0)
    noise = rng.integers(0, 255, (width, width, 3), dtype=np.uint8)
    return cv2.GaussianBlur(noise, (0, 0), 3)


def machine() -> str:
    try:
        import torch

        return (f"{platform.processor() or platform.machine()} | {platform.system()} {platform.release()} | "
                f"torch {torch.__version__} | threads {torch.get_num_threads()}")
    except Exception:  # noqa: BLE001 - informational only
        return f"{platform.system()} {platform.release()}"


def sustained_fps(detector: Detector, frame: np.ndarray, seconds: float) -> float:
    """Frames per second actually sustained over a wall-clock window.

    The per-frame mean and this number disagree when the CPU throttles or shares
    cores with other work. Both are printed so neither can flatter the other.
    """
    started = time.perf_counter()
    frames = 0
    while time.perf_counter() - started < seconds:
        detector.predict(frame)
        frames += 1
    elapsed = time.perf_counter() - started
    return frames / elapsed if elapsed > 0 else 0.0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m src.benchmark", description="Measure inference speed.")
    add_common_arguments(parser)
    parser.add_argument("--models", nargs="+", default=None,
                        help="One or more weights files/names (default: model.weights).")
    parser.add_argument("--sizes", nargs="+", type=int, default=[640, 480, 320],
                        help="Inference sizes to test (default: 640 480 320).")
    parser.add_argument("--runs", type=int, default=30, help="Timed frames per configuration (default 30).")
    parser.add_argument("--seconds", type=float, default=6.0,
                        help="Wall-clock window for the sustained FPS column (default 6).")
    parser.add_argument("--soak", type=float, default=4.0,
                        help="Seconds of inference before timing, so the CPU is already hot."
                        " Without this the first rows look faster than the machine can hold (default 4).")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)
    setup_logging(args.verbose)
    settings = apply_overrides(load_settings(args.config), args)
    models = args.models or [settings.model.weights]

    frame = sample_frame()
    rows: list[tuple[str, int, dict, float]] = []
    for weights in models:
        for size in args.sizes:
            detector = Detector(ModelSettings(
                weights=weights,
                confidence=settings.model.confidence,
                iou=settings.model.iou,
                imgsz=size,
                max_detections=settings.model.max_detections,
                device=settings.model.device,
            ))
            detector.set_threads(settings.performance.torch_threads)
            try:
                detector.load()
            except RuntimeError as exc:
                log.warning("Skipping %s: %s", weights, exc)
                break
            detector.warm_up()
            # Soak first: a laptop boosts for a few seconds, so timing straight
            # after load reports a frame rate the machine cannot sustain.
            sustained_fps(detector, frame, args.soak)
            stats = detector.benchmark(frame, runs=args.runs)
            measured = sustained_fps(detector, frame, args.seconds)
            rows.append((Path(weights).name, size, stats, measured))
            log.info("%-14s imgsz=%-4d %5.1f ms -> %5.1f timed, %.1f sustained FPS",
                     Path(weights).name, size, stats["wall_ms"], stats["fps"], measured)

    if not rows:
        log.error("Nothing could be benchmarked.")
        return 1

    source = SAMPLE.name if SAMPLE.exists() else "synthetic noise"
    print()
    print(f"Machine: {machine()}")
    print(f"Frame:   {frame.shape[1]}x{frame.shape[0]} ({source})")
    print(f"Method:  {args.runs} timed frames after warm-up, then {args.seconds:.0f}s sustained")
    print()
    header = f"{"model":<14}{"imgsz":>6}{"pre":>7}{"infer":>8}{"post":>7}{"total":>8}{"p95":>8}{"FPS":>7}{"sustain":>9}"
    print(header)
    print("-" * len(header))
    for name, size, s, measured in rows:
        print(f"{name:<14}{size:>6}{s["preprocess"]:>7.1f}{s["inference"]:>8.1f}{s["postprocess"]:>7.1f}"
              f"{s["wall_ms"]:>8.1f}{s["wall_ms_p95"]:>8.1f}{s["fps"]:>7.1f}{measured:>9.1f}")
    print()
    print("pre/infer/post/total/p95 are milliseconds per frame; FPS = 1000 / total.")
    print("sustain is frames per second over a wall-clock window (everything included).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
