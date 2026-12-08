"""Model-level checks. These load real weights, so they are the slow tests."""

import cv2
import numpy as np
import pytest

from src.config import PROJECT_ROOT, load_settings

pytestmark = pytest.mark.slow

SAMPLE = PROJECT_ROOT / "samples" / "sample_scene.png"


@pytest.fixture(scope="module")
def detector():
    from src.detector import Detector

    det = Detector(load_settings().model)
    det.load()
    det.warm_up(frames=1)
    return det


def test_detector_reports_coco_classes(detector):
    names = detector.class_names()
    assert names[0] == "person" and names[41] == "cup"
    assert len(names) == 80


def test_boxes_are_integers_inside_the_frame(detector):
    frame = np.zeros((240, 320, 3), np.uint8)
    for item in detector.predict(frame):
        x1, y1, x2, y2 = item["box"]
        assert all(isinstance(v, int) for v in (x1, y1, x2, y2))
        assert 0 <= x1 <= x2 < 320 and 0 <= y1 <= y2 < 240


def test_the_reference_photo_finds_a_person(detector):
    frame = cv2.imread(str(SAMPLE))
    assert frame is not None, "samples/sample_scene.png is missing"
    labels = [detector.class_names()[item["cls"]] for item in detector.predict(frame)]
    assert "person" in labels, f"expected a person, got {labels}"


def test_benchmark_measures_every_stage(detector):
    stats = detector.benchmark(cv2.imread(str(SAMPLE)), runs=3)
    for key in ("preprocess", "inference", "postprocess", "wall_ms", "wall_ms_p95", "fps"):
        assert stats[key] > 0
    assert stats["wall_ms"] >= stats["inference"]
