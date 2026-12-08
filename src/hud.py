"""Dashboard panels: the performance read-out, the class legend and the key map.

These reuse the same class colours as the boxes, so the legend doubles as the
key to the scene: a filled chip in the legend is the same colour as the box
and label of every object of that class.
"""

from __future__ import annotations

from collections import Counter
from typing import Iterable, Sequence

import cv2
import numpy as np

from .engine import Detection, FrameStats
from .palette import colour_for, text_colour_for

# The same font as drawing.py, repeated rather than imported: hud is a leaf
# module and importing it from drawing avoids a circular import.
FONT = cv2.FONT_HERSHEY_SIMPLEX

PANEL_FILL = (32, 32, 32)
PANEL_ALPHA = 0.72
INK = (240, 240, 240)
ACCENT = (120, 220, 120)
MUTED = (170, 170, 170)


def _panel(frame: np.ndarray, rect: tuple[int, int, int, int]) -> None:
    """Translucent dark rectangle, clipped to the frame."""
    h, w = frame.shape[:2]
    x1, y1 = max(0, rect[0]), max(0, rect[1])
    x2, y2 = min(w - 1, rect[2]), min(h - 1, rect[3])
    if x2 <= x1 or y2 <= y1:
        return
    roi = frame[y1:y2, x1:x2]
    overlay = np.full_like(roi, PANEL_FILL)
    cv2.addWeighted(overlay, PANEL_ALPHA, roi, 1 - PANEL_ALPHA, 0, dst=roi)


def _shadowed(frame, text: str, origin: tuple[int, int], scale: float, colour) -> None:
    """Text with a dark outline, readable over any background."""
    cv2.putText(frame, text, origin, FONT, scale, (10, 10, 10), 3, cv2.LINE_AA)
    cv2.putText(frame, text, origin, FONT, scale, colour, 1, cv2.LINE_AA)


def draw_hud(
    frame: np.ndarray,
    stats: FrameStats,
    *,
    font_scale: float = 0.6,
    track: bool = False,
    source: str | None = None,
) -> np.ndarray:
    """Top-left performance block: FPS, inference time, object count."""
    small = font_scale * 0.8
    lines = [
        (f"FPS {stats.fps:5.1f}" + ("  (reused boxes)" if stats.skipped else ""), ACCENT),
        (f"Inference {stats.inference_ms:5.1f} ms", INK),
        (f"Objects {stats.count:3d}" + ("  (tracked)" if track else ""), INK),
    ]
    if source:
        lines.append((source, MUTED))

    pad, gap = 9, 5
    metrics = [cv2.getTextSize(text, FONT, small, 1) for text, _ in lines]
    panel_w = max(m[0][0] for m in metrics) + 2 * pad
    line_h = [th + tb for (_, th), tb in metrics]
    panel_h = sum(line_h) + gap * (len(lines) - 1) + 2 * pad
    _panel(frame, (8, 8, 8 + panel_w, 8 + panel_h))

    y = 8 + pad
    for (text, colour), (_, th), h in zip(lines, [m[0] for m in metrics], line_h):
        cv2.putText(frame, text, (8 + pad, y + th), FONT, small, colour, 1, cv2.LINE_AA)
        y += h + gap
    return frame


def draw_legend(
    frame: np.ndarray,
    detections: Iterable[Detection],
    class_names: dict[int, str],
    *,
    font_scale: float = 0.6,
) -> np.ndarray:
    """Bottom-right roll-up: one colour chip per class present, with counts."""
    counts = Counter(det.label for det in detections)
    if not counts:
        return frame
    entries = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))

    h, w = frame.shape[:2]
    small = font_scale * 0.72
    pad, gap, swatch = 8, 6, 12
    rows = [(f"{name}  x{count}" if count > 1 else name, colour_for(name)) for name, count in entries]
    metrics = [cv2.getTextSize(text, FONT, small, 1) for text, _ in rows]
    row_h = [th + tb for (_, th), tb in metrics]
    panel_w = swatch + 6 + max(m[0][0] for m in metrics) + 2 * pad
    panel_h = sum(row_h) + gap * (len(rows) - 1) + 2 * pad
    x1 = max(8, w - panel_w - 8)
    y1 = max(8, h - panel_h - 8)
    _panel(frame, (x1, y1, x1 + panel_w, y1 + panel_h))

    y = y1 + pad
    for (text, colour), (_, th), rh in zip(rows, [m[0] for m in metrics], row_h):
        cv2.rectangle(frame, (x1 + pad, y + 2), (x1 + pad + swatch, y + rh - 2), colour, -1, cv2.LINE_AA)
        cv2.putText(frame, text, (x1 + pad + swatch + 6, y + th), FONT, small, INK, 1, cv2.LINE_AA)
        y += rh + gap
    return frame


def draw_help(frame: np.ndarray, lines: Sequence[str], *, font_scale: float = 0.6) -> np.ndarray:
    """Bottom-left key map, faint enough not to compete with the detections."""
    small = font_scale * 0.58
    metrics = [cv2.getTextSize(line, FONT, small, 1) for line in lines]
    line_h = [th + tb + 2 for (_, th), tb in metrics]
    h = frame.shape[0]
    y = h - 10 - sum(line_h)
    x = 10
    for line, (_, th), lh in zip(lines, [m[0] for m in metrics], line_h):
        _shadowed(frame, line, (x, y + th), small, (215, 215, 215))
        y += lh
    return frame
