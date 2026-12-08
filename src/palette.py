"""A fixed, visually distinct colour per COCO class.

The reference design gives every category its own colour and reuses that same
colour for the box, the filled label chip and the legend, so a class can be
tracked across the scene without reading text. These 80 colours were picked by
hand: bright enough to read on a dark UI, saturated (never white or black) and
nudged apart for classes that tend to share a scene (person / cup / chair /
backpack are green / purple / amber / red). The HSV fallback below keeps any
future class beyond COCO equally distinguishable.
"""

from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np

COCO_NAMES: tuple[str, ...] = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup", "fork",
    "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange", "broccoli",
    "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant",
    "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard",
    "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book",
    "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush",
)

_COCO_BGR: dict[str, tuple[int, int, int]] = {
    "person": (96, 220, 96),
    "bicycle": (60, 200, 240),
    "car": (232, 176, 32),
    "motorcycle": (64, 96, 236),
    "airplane": (220, 160, 70),
    "bus": (40, 120, 240),
    "train": (170, 90, 240),
    "truck": (90, 60, 200),
    "boat": (200, 180, 70),
    "traffic light": (80, 200, 230),
    "fire hydrant": (255, 130, 50),
    "stop sign": (60, 60, 225),
    "parking meter": (140, 190, 90),
    "bench": (120, 110, 220),
    "bird": (90, 220, 210),
    "cat": (240, 170, 110),
    "dog": (70, 150, 200),
    "horse": (180, 140, 60),
    "sheep": (200, 205, 235),
    "cow": (110, 105, 190),
    "elephant": (170, 170, 190),
    "bear": (70, 110, 160),
    "zebra": (215, 215, 215),
    "giraffe": (70, 180, 210),
    "backpack": (70, 70, 235),
    "umbrella": (250, 170, 60),
    "handbag": (200, 130, 230),
    "tie": (60, 140, 110),
    "suitcase": (140, 80, 210),
    "frisbee": (60, 150, 160),
    "skis": (40, 180, 230),
    "snowboard": (120, 200, 210),
    "sports ball": (30, 90, 250),
    "kite": (170, 200, 80),
    "baseball bat": (200, 170, 120),
    "baseball glove": (100, 90, 160),
    "skateboard": (210, 140, 180),
    "surfboard": (160, 200, 110),
    "tennis racket": (90, 95, 140),
    "bottle": (70, 210, 170),
    "wine glass": (230, 110, 110),
    "cup": (210, 90, 200),
    "fork": (110, 210, 210),
    "knife": (190, 190, 120),
    "spoon": (150, 160, 180),
    "bowl": (110, 160, 220),
    "banana": (60, 225, 250),
    "apple": (70, 120, 240),
    "sandwich": (180, 190, 160),
    "orange": (80, 170, 255),
    "broccoli": (110, 180, 70),
    "carrot": (110, 140, 240),
    "hot dog": (90, 210, 150),
    "pizza": (130, 210, 250),
    "donut": (90, 120, 220),
    "cake": (180, 90, 180),
    "chair": (30, 175, 255),
    "couch": (140, 120, 235),
    "potted plant": (60, 200, 100),
    "bed": (210, 160, 200),
    "dining table": (140, 75, 140),
    "toilet": (190, 160, 60),
    "tv": (60, 170, 230),
    "laptop": (170, 220, 80),
    "mouse": (90, 140, 200),
    "remote": (150, 175, 215),
    "keyboard": (70, 130, 140),
    "cell phone": (230, 120, 120),
    "microwave": (205, 155, 100),
    "oven": (120, 120, 180),
    "toaster": (100, 160, 190),
    "sink": (210, 205, 150),
    "refrigerator": (70, 60, 160),
    "book": (160, 160, 100),
    "clock": (65, 155, 255),
    "vase": (230, 110, 170),
    "scissors": (160, 200, 140),
    "teddy bear": (60, 190, 150),
    "hair drier": (120, 95, 190),
    "toothbrush": (30, 70, 210),
}


@lru_cache(maxsize=256)
def _fallback_colour(name: str) -> tuple[int, int, int]:
    """Deterministic, well-spaced colour for any class outside the COCO list."""
    digest = sum((i + 1) * ord(ch) for i, ch in enumerate(name))
    hue = (digest * 47) % 180  # OpenCV hue is 0-179
    hsv = np.uint8([[[hue, 220, 240]]])
    b, g, r = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]
    return int(b), int(g), int(r)


def colour_for(name: str) -> tuple[int, int, int]:
    """The BGR colour for one class name. Known COCO classes, else a hashed hue.

    Always resolves. Callers use ``colour_for(...)`` or ``class_palette(...)``
    rather than a raw ``dict.get`` with a fallback, because a silent grey default
    would make a new or simulated class look like a drawing bug.
    """
    return _COCO_BGR.get(name, _fallback_colour(name))


@lru_cache(maxsize=256)
def class_palette(names: tuple[str, ...]) -> dict[str, tuple[int, int, int]]:
    """Map every class name to a stable BGR colour.

    Args:
        names: The model class names, in index order. A tuple so the result can
            be cached; pass ``tuple(model.names.values())``.

    Returns:
        ``{class_name: (b, g, r)}``.
    """
    return {name: colour_for(name) for name in names}


def text_colour_for(bgr: tuple[int, int, int]) -> tuple[int, int, int]:
    """Black or white, whichever reads better on top of ``bgr``.

    Uses the Rec.601 luma of the fill colour so light chips get dark ink and
    saturated chips get white ink; every COCO colour above lands on black or
    white readably.
    """
    b, g, r = bgr
    luma = 0.114 * b + 0.587 * g + 0.299 * r
    return (20, 20, 20) if luma > 160 else (255, 255, 255)
