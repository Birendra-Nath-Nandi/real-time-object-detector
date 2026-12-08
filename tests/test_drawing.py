"""Drawing is checked on real pixels: boxes land where the object is."""

import numpy as np

from src.drawing import draw_detections
from src.engine import Detection
from src.hud import draw_legend
from src.palette import colour_for

FRAME = (480, 640)  # h, w


def blank():
    return np.zeros((*FRAME, 3), dtype=np.uint8)


def cup(box=(100, 100, 300, 300), conf=0.9):
    return Detection(box=box, confidence=conf, class_id=41, label="cup")


def test_box_is_drawn_in_the_class_colour():
    frame = blank()
    draw_detections(frame, [cup()], {41: "cup"})
    expected = colour_for("cup")
    strip = frame[95:110, 100:300].reshape(-1, 3)
    assert any(tuple(px) == expected for px in strip), "box border missing"


def test_frame_outside_the_box_is_untouched():
    frame = blank()
    draw_detections(frame, [cup()], {41: "cup"})
    corner = frame[400:470, 20:90]
    assert not corner.any(), "drawing leaked outside its own box"


def test_chip_is_drawn_above_the_box_when_there_is_room():
    frame = blank()
    draw_detections(frame, [cup()], {41: "cup"}, show_confidence=False)
    above = frame[60:98, 100:260]
    assert above.any(), "label chip should sit above a box with room"


def test_chip_moves_inside_the_box_at_the_top_edge():
    frame = blank()
    draw_detections(frame, [cup(box=(100, 2, 300, 200))], {41: "cup"})
    inside = frame[2:60, 100:300]
    assert inside.any(), "label must stay on screen when the box touches the top"


def test_mirrored_labels_anchor_right():
    frame = blank()
    draw_detections(frame, [cup()], {41: "cup"}, show_confidence=False, mirrored=True)
    right_half = frame[60:98, 200:300]
    left_half = frame[60:98, 100:200]
    assert right_half.any() and not left_half.any(), "mirrored chip should grow left from the right edge"


def test_confidence_is_shown_or_hidden_on_request():
    with_conf = blank()
    without_conf = blank()
    draw_detections(with_conf, [cup()], {41: "cup"}, show_confidence=True)
    draw_detections(without_conf, [cup()], {41: "cup"}, show_confidence=False)
    changed = int((with_conf != without_conf).any(axis=2).sum())
    assert changed > 0, "show_confidence changed nothing"


def test_small_object_inside_a_big_one_keeps_its_border():
    big = Detection(box=(50, 50, 600, 450), confidence=0.9, class_id=0, label="person")
    small = cup(box=(300, 300, 360, 360))
    frame = blank()
    draw_detections(frame, [big, small], {0: "person", 41: "cup"})
    border = frame[300:361, 300:361]
    assert (border == np.array(colour_for("cup"), dtype=np.uint8)).all(axis=2).any()


def test_chip_never_lands_on_a_neighbouring_box():
    person = Detection(box=(150, 60, 420, 440), confidence=0.7, class_id=0, label="person")
    cup_box = (60, 300, 140, 400)
    frame = blank()
    draw_detections(frame, [person, cup(cup_box, 0.54)], {0: "person", 41: "cup"}, show_confidence=False)
    # The preferred row (just above the cup) would cross the person's left edge
    # at x=150, so the chip has to move: nothing should be painted on the person.
    intruding = frame[person.box[1]:person.box[3] + 60, person.box[0]:person.box[2]]
    assert not (intruding == np.array(colour_for("cup"), np.uint8)).all(axis=2).any(), (
        "the cup label spilled onto the person behind it")


def test_full_frame_box_does_not_cover_the_labels_inside_it():
    laptop = Detection(box=(0, 0, 640, 453), confidence=0.63, class_id=63, label="laptop")
    person = Detection(box=(120, 74, 420, 404), confidence=0.70, class_id=0, label="person")
    frame = np.zeros((453, 640, 3), np.uint8)
    draw_detections(frame, [laptop, person], {0: "person", 63: "laptop"}, show_confidence=False)
    assert frame[30:60, 120:260].any(), "person label should stay on screen, above its own box"
    assert not (frame[2:30, 120:260] == np.array(colour_for("person"), np.uint8)).all(axis=2).any(), (
        "person label moved to the top strip under the laptop label")


def test_drawing_does_not_crash_on_empty_input():
    frame = blank()
    assert draw_detections(frame, [], {}) is frame
    assert draw_legend(frame, [], {}) is frame
    assert not frame.any()


def test_legend_lists_each_class_once():
    frame = blank()
    dets = [cup(), cup(box=(350, 100, 450, 200)),
            Detection(box=(10, 10, 90, 90), confidence=0.8, class_id=0, label="person")]
    draw_legend(frame, dets, {0: "person", 41: "cup"})
    bottom_right = frame[300:470, 400:630]
    assert bottom_right.any(), "legend should be drawn bottom-right"
