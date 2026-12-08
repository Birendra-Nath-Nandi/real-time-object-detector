"""Batch-process a folder of images: annotated copies plus a CSV detection table.

    python -m src.batch data/images output/batch

One row per detected object (class, confidence, box) in detections.csv, so any
number quoted from a batch run can be re-derived from the file afterwards.
"""

from __future__ import annotations

import argparse
import csv
import logging
import sys
import time
from pathlib import Path

from .config import add_common_arguments, apply_overrides, load_settings
from .engine import DetectionEngine
from .image import annotate, collect_images, read_image, save_image
from .logging_setup import setup_logging

log = logging.getLogger(__name__)

FIELDS = ["image", "class", "confidence", "x1", "y1", "x2", "y2"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m src.batch", description="Annotate a folder of images.")
    add_common_arguments(parser)
    parser.add_argument("input_dir", help="Folder of images.")
    parser.add_argument("output_dir", nargs="?", default="output/batch",
                        help="Where annotated images and detections.csv go (default: output/batch).")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)
    setup_logging(args.verbose)
    settings = apply_overrides(load_settings(args.config), args)

    try:
        images = collect_images([args.input_dir])
        if not images:
            raise RuntimeError(f"No images found in {args.input_dir}")
        engine = DetectionEngine(settings).load()
    except RuntimeError as exc:
        log.error("%s", exc)
        return 1

    output_dir = Path(args.output_dir)
    rows: list[dict[str, object]] = []
    failures = 0
    started = time.perf_counter()

    for index, image in enumerate(images, start=1):
        try:
            frame = read_image(image)
            detections = engine.process(frame)
            save_image(output_dir / f"{image.stem}_detected{image.suffix}",
                       annotate(frame, detections, engine.class_names, settings))
        except RuntimeError as exc:
            log.warning("Skipping %s: %s", image.name, exc)
            failures += 1
            continue
        for det in detections:
            rows.append({
                "image": image.name,
                "class": det.label,
                "confidence": f"{det.confidence:.4f}",
                "x1": det.box[0], "y1": det.box[1], "x2": det.box[2], "y2": det.box[3],
            })
        log.info("[%d/%d] %s: %d object(s)", index, len(images), image.name, len(detections))

    csv_path = output_dir / "detections.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    seconds = time.perf_counter() - started
    ok = len(images) - failures
    log.info("Done: %d image(s), %d object(s), %d failure(s) in %.1fs", ok, len(rows), failures, seconds)
    log.info("Annotated images -> %s", output_dir)
    log.info("Detection table  -> %s", csv_path)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
