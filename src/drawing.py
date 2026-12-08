"""Drawing overlays: class-coloured boxes, filled label chips, HUD and legend.

Two ideas carry the whole look:

1. Every class owns one colour, used for both its box and its label chip.
2. Labels are solid chips of that colour with contrast-aware ink, so they stay
   readable over any background instead of relying on thin outlined text.

Boxes are nested, not stacked: the largest comes first and smaller ones are
drawn on top, so a small cup inside a person keeps its own outline. All boxes
are painted before any label, so an overlapping box can never clip a label.
A label that would cover a neighbouring object or another label moves down the
frame instead - `_free` has the rules. Without that, a full-frame "laptop" box
took the whole top strip and buried the person label.

Panel geometry (the HUD block, legend and key map) lives in hud.py.
"""

from __future__ import annotations

from collections import Counter
from typing import Iterable, Sequence

import cv2
import numpy as np

from .engine import Detection, FrameStats
from .palette import colour_for, text_colour_for

# Panels and the key map live in hud.py; they are re-exported here so callers
# (and the tests) can import everything visual from one module.
from .hud import draw_help, draw_hud, draw_legend  # noqa: E402,F401

FONT = cv2.FONT_HERSHEY_SIMPLEX


def _chip(
    image: np.ndarray,
    text: str,
    origin: tuple[int, int],
    fill: tuple[int, int, int],
    font_scale: float,
    thickness: int = 1,
    padding: int = 4,
) -> tuple[int, int, int, int]:
    """Draw ``text`` on a filled rounded-ish chip whose top-left is ``origin``.

    Returns the chip rectangle (x1, y1, x2, y2) so callers can place neighbours.
    """
    (text_w, text_h), baseline = cv2.getTextSize(text, FONT, font_scale, thickness)
    x1, y1 = origin
    x2 = x1 + text_w + 2 * padding
    y2 = y1 + text_h + baseline + 2 * padding
    h, w = image.shape[:2]
    x1c, y1c = max(0, x1), max(0, y1)
    x2c, y2c = min(w - 1, x2), min(h - 1, y2)
    if x2c > x1c and y2c > y1c:
        cv2.rectangle(image, (x1c, y1c), (x2c, y2c), fill, -1, cv2.LINE_AA)
        cv2.putText(
            image, text, (x1 + padding, y2 - baseline - padding + 1),
            FONT, font_scale, text_colour_for(fill), thickness, cv2.LINE_AA,
        )
    return x1, y1, x2, y2


def draw_detections(
    frame: np.ndarray,
    detections: Sequence[Detection],
    class_names: dict[int, str],
    *,
    thickness: int = 2,
    font_scale: float = 0.6,
    show_confidence: bool = True,
    mirrored: bool = False,
) -> np.ndarray:
    """Draw every detection in place and return the frame.

    Args:
        mirrored: True when the frame was flipped for a selfie view. Labels are
            then anchored on the right edge and grow leftwards, so they still
            sit inside the box on screen.

    Every box is drawn before every label. Drawing label-then-next-box instead
    would let an overlapping box paint over an earlier label - the failure that
    makes crowded scenes unreadable.
    """
    pad = max(4, thickness * 2)
    _ = class_names  # colours are per class name; kept for a stable call signature

    # Paint the largest boxes first so a small object nested inside a big one
    # stays visible. Paint the chip after every box so a later box cannot clip it.
    ordered = sorted(detections, key=lambda d: _area(d.box), reverse=True)
    h, w = frame.shape[:2]
    for det in ordered:
        colour = colour_for(det.label)
        x1, y1, x2, y2 = det.box
        inset = thickness
        cv2.rectangle(
            frame,
            (x1 + inset, y1 + inset),
            (max(x1 + inset, x2 - inset), max(y1 + inset, y2 - inset)),
            colour,
            thickness,
            cv2.LINE_AA,
        )

    # Chips are placed largest box first and remember where they landed: a
    # small object nested inside a big one must move its label rather than
    # overprint the parent label.
    placed: list[tuple[tuple[int, int, int, int], tuple[int, int, int, int]]] = []
    for det in ordered:
        colour = colour_for(det.label)
        x1, y1, x2, y2 = det.box
        text = det.label
        if det.track_id is not None:
            text = f"{text} #{det.track_id}"
        if show_confidence:
            text = f"{text} {det.confidence:.2f}"

        (text_w, text_h), baseline = cv2.getTextSize(text, FONT, font_scale, 1)
        chip_w = text_w + 2 * pad
        chip_h = text_h + baseline + 2 * pad
        chip_x = _clamp(x2 - chip_w if mirrored else x1, 0, w - chip_w - 1)
        # Candidate rows, best first: just above the box (like reference
        # annotation UIs), at the top of the box, then just below it. The
        # middle option matters for an object whose box nearly fills the
        # frame - a full-frame laptop would otherwise take the top strip.
        candidates = [y1 - chip_h, y1, y2]
        rect = None
        for top in candidates:
            probe = (chip_x, top, chip_x + chip_w, top + chip_h)
            if 0 <= top <= h - chip_h - 1 and _free(probe, placed, det.box):
                rect = probe
                break
        if rect is None:
            # No preferred row works. Step downwards from the top of the box
            # until the label clears its neighbours; that is what keeps a
            # full-frame object from covering the whole top strip.
            for top in range(_clamp(y1, 0, h - chip_h - 1), h - chip_h):
                probe = (chip_x, top, chip_x + chip_w, top + chip_h)
                if _free(probe, placed, det.box):
                    rect = probe
                    break
        if rect is None:
            top = _clamp(placed[-1][0][3] + 2 if placed else y1, 0, h - chip_h - 1)
            rect = (chip_x, top, chip_x + chip_w, top + chip_h)
        placed.append((_chip(frame, text, (chip_x, rect[1]), colour, font_scale, 1, pad), det.box))
    return frame


def _clamp(value: int, low: int, high: int) -> int:
    return max(low, min(high, value))


def _overlaps(a: Sequence[int], b: Sequence[int]) -> bool:
    """True when two rectangles share more than their border."""
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def _free(chip: Sequence[int], placed, box: Sequence[int]) -> bool:
    """True when a chip can go here without hiding a neighbour's label.

    Three rules: never overlap a chip already placed, never spill onto
    another object's box, and stay on screen. ``placed`` holds
    ``(chip_rect, box)`` pairs, largest box first, so the chip of an object
    nested inside another can never cover the outer object's label.
    """
    return not any(_overlaps(chip, other) or _overlaps(chip, owner) for other, owner in placed)


def _area(box: Sequence[int]) -> int:
    x1, y1, x2, y2 = box
    return max(0, x2 - x1) * max(0, y2 - y1)
