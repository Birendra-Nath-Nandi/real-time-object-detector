"""Check which cameras OpenCV can actually open.

    python -m src.camera_check                  # probe indexes 0-4
    python -m src.camera_check --max-index 2 --save

When a detector window fails to start the cause is usually the camera, not the
model. This prints what each index/backend combination returns, in seconds, and
can save a snapshot of the first frame that works.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2

from .logging_setup import setup_logging
from .video_io import BACKENDS

# A few grab attempts per combination: this script must stay quick even when
# every index is dead, and a failing DSHOW open can take seconds on Windows.
ATTEMPTS = 3


def probe(index: int, backend: str) -> tuple[bool, str]:
    """Open one camera/backend pair and grab a frame. Returns (worked, detail)."""
    flag = BACKENDS[backend]
    started = time.perf_counter()
    cap = cv2.VideoCapture(index) if flag is None else cv2.VideoCapture(index, flag)
    try:
        if not cap.isOpened():
            return False, "not opened"
        frame = None
        for _ in range(ATTEMPTS):
            ok, candidate = cap.read()
            if ok and candidate is not None and candidate.size:
                frame = candidate
                break
        if frame is None:
            return False, "opened, no frames"
        # Report the size that was actually delivered, not what the driver claims.
        h, w = frame.shape[:2]
        elapsed = time.perf_counter() - started
        return True, f"{w}x{h} ({elapsed:.1f}s to first frame)"
    finally:
        cap.release()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m src.camera_check", description="Diagnose webcam access.")
    parser.add_argument("--max-index", type=int, default=4, help="Highest camera index to try (default 4).")
    parser.add_argument("--save", action="store_true", help="Save the first working frame to output/camera_check.png.")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)
    setup_logging(args.verbose)

    print(f"OpenCV {cv2.__version__}")
    working: list[tuple[int, str, str]] = []
    for index in range(args.max_index + 1):
        for backend in BACKENDS:
            ok, detail = probe(index, backend)
            status = "OK  " if ok else "fail"
            print(f"  camera {index}  {backend:5s}  {status}  {detail}")
            if ok:
                working.append((index, backend, detail))

    print()
    if not working:
        print("No camera could be opened.")
        print("  - Is the camera connected and not in use by another app (Teams, Zoom, OBS, browser)?")
        print("  - Windows Settings > Privacy & security > Camera: allow desktop apps.")
        print("  - Laptop with a camera switch/key (Fn + camera key)?")
        print("  - Try the phone-as-webcam route, or run with --video clip.mp4 / --synthetic.")
        return 1

    index, backend, detail = working[0]
    print(f"Best option: camera {index} via {backend} ({detail})")
    print(f"Use it with:  python -m src.demo --camera {index} --camera-backend {backend}")

    if args.save:
        flag = BACKENDS[backend]
        cap = cv2.VideoCapture(index) if flag is None else cv2.VideoCapture(index, flag)
        try:
            for _ in range(ATTEMPTS):
                ok, frame = cap.read()
                if ok and frame is not None:
                    break
        finally:
            cap.release()
        out = Path("output/camera_check.png")
        out.parent.mkdir(parents=True, exist_ok=True)
        if frame is not None and cv2.imwrite(str(out), frame):
            print(f"Snapshot saved to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
