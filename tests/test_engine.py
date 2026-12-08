"""Engine bookkeeping: smoothing, frame skipping, and stops that stay honest."""

import numpy as np
import pytest

from src.config import load_settings
from src.engine import DetectionEngine, _EmaBoxes


class FakeDetector:
    """Stands in for the YOLO wrapper so no model is loaded in these tests."""

    def __init__(self, boxes):
        self.boxes = boxes
        self.calls = 0

    def set_threads(self, threads):
        self.threads = threads

    def load(self):
        return self

    def warm_up(self, frames: int = 3):
        return None

    def class_names(self):
        return {41: "cup"}

    def predict(self, frame, track=False, tracker="bytetrack.yaml"):
        self.calls += 1
        return self.boxes


def engine_with(boxes, track=False):
    settings = load_settings()
    settings.performance.track = track
    return DetectionEngine(settings, detector=FakeDetector(boxes))


def test_process_returns_labelled_detections():
    engine = engine_with([{"box": [10, 20, 110, 220], "conf": 0.8, "cls": 41, "id": None}])
    frame = np.zeros((240, 240, 3), np.uint8)
    dets = engine.process(frame)
    assert len(dets) == 1
    assert dets[0].label == "cup"
    assert dets[0].box == (10, 20, 110, 220)
    assert dets[0].center == (60, 120)
    assert engine.stats.per_class["cup"] == 1


def test_process_every_skips_inference_but_keeps_last_boxes():
    engine = engine_with([{"box": [0, 0, 50, 50], "conf": 0.9, "cls": 41, "id": None}])
    frame = np.zeros((240, 240, 3), np.uint8)
    first = engine.process_every(frame, 2)
    detector = engine.detector
    calls_after_first = detector.calls
    second = engine.process_every(frame, 2)
    assert detector.calls == calls_after_first, "skipped frame still ran the model"
    assert second is first, "skipped frame should reuse the previous detections"
    assert engine.last_stats.skipped is True


def test_ema_moves_boxes_toward_the_measurement():
    smoother = _EmaBoxes(0.5)
    first = smoother.update(1, [0, 0, 100, 100])
    assert first == (0, 0, 100, 100)
    moved = smoother.update(1, [20, 20, 120, 120])
    assert moved[0] > 0 and moved[0] < 20, "smoothed box should lag the jump"


def test_ema_is_a_no_op_when_disabled_or_untracked():
    smoother = _EmaBoxes(0.0)
    assert smoother.update(1, [0, 0, 10, 10]) == (0, 0, 10, 10)
    assert smoother.update(1, [100, 100, 200, 200]) == (100, 100, 200, 200)
    tracked_off = _EmaBoxes(0.9)
    assert tracked_off.update(None, [5, 5, 50, 50]) == (5, 5, 50, 50)
