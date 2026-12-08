"""Annotate still images.

    python -m src.image photo.jpg                      -> output/photo_detected.png
    python -m src.image photo.jpg -o annotated.png
    python -m src.image data/images                    -> one file per image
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
from .ui import annotate_frame

log = logging.getLogger(__name__)

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def read_image(path: Path) -> "cv2.Mat":
    """cv2.imread that fails loudly (it returns None instead of raising)."""
    frame = cv2.imread(str(path))
    if frame is None:
        raise RuntimeError(f"Could not read image: {path}")
    return frame


def annotate(
    frame,
    detections: list[Detection],
    class_names: dict[int, str],
    settings,
):
    """Draw boxes, chips and (optionally) the legend onto ``frame`` in place.

    Uses the same renderer as the live view, minus the performance HUD: a still
    has no frame rate to report.
    """
    return annotate_frame(
        frame, detections, class_names, settings, FrameStats(count=len(detections)),
        show_legend_panel=settings.display.show_legend, show_stats=False,
    )


def save_image(path: Path, frame) -> None:
    """cv2.imwrite that fails loudly and creates the folder when needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), frame):
        raise RuntimeError(f"Could not write {path}")


def collect_images(targets: list[str]) -> list[Path]:
    """Expand files and folders into an ordered list of image paths."""
    images: list[Path] = []
    for target in targets:
        path = Path(target)
        if path.is_dir():
            images.extend(sorted(p for p in path.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES))
        elif path.suffix.lower() in IMAGE_SUFFIXES:
            images.append(path)
        else:
            raise RuntimeError(f"Not an image file: {target}")
    return images


def describe(detections: list[Detection]) -> str:
    return ", ".join(f"{d.label} {d.confidence:.2f}" for d in detections) or "nothing detected"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m src.image", description="Detect objects in still images.")
    add_common_arguments(parser)
    parser.add_argument("inputs", nargs="+", help="Image files or folders.")
    parser.add_argument("-o", "--output", default="output", help="Output folder, or a .png path with one input.")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)
    setup_logging(args.verbose)
    settings = apply_overrides(load_settings(args.config), args)

    try:
        images = collect_images(args.inputs)
        if not images:
            raise RuntimeError("No images found in: " + ", ".join(args.inputs))
        output = Path(args.output)
        explicit_file = len(images) == 1 and output.suffix.lower() in IMAGE_SUFFIXES
        engine = DetectionEngine(settings).load()

        total = 0
        for image in images:
            frame = read_image(image)
            detections = engine.process(frame)
            out_path = output if explicit_file else output / f"{image.stem}_detected{image.suffix}"
            save_image(out_path, annotate(frame, detections, engine.class_names, settings))
            total += len(detections)
            log.info("%s -> %s: %s", image.name, out_path, describe(detections))
    except RuntimeError as exc:
        log.error("%s", exc)
        return 1

    log.info("Done: %d image(s), %d object(s).", len(images), total)
    return 0


if __name__ == "__main__":
    sys.exit(main())
