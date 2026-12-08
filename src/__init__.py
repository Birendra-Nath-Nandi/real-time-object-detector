"""Real-time object detection: YOLO inference, drawing, tracking and the live viewer."""

from .config import Settings, load_settings
from .detector import Detector
from .drawing import draw_detections
from .engine import Detection, DetectionEngine, FrameStats
from .hud import draw_help, draw_hud, draw_legend
from .palette import class_palette, colour_for, text_colour_for
from .ui import RunResult, annotate_frame, run_display

__version__ = "1.0.0"

__all__ = [
    "Detection",
    "DetectionEngine",
    "Detector",
    "FrameStats",
    "RunResult",
    "Settings",
    "annotate_frame",
    "class_palette",
    "colour_for",
    "draw_detections",
    "draw_help",
    "draw_hud",
    "draw_legend",
    "load_settings",
    "run_display",
    "text_colour_for",
]
