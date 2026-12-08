"""End-to-end checks that need no camera: the synthetic source and the CLI."""

import numpy as np
import pytest

from src.config import load_settings
from src.demo import GroundTruthEngine, build_parser, main
from src.ui import annotate_frame, format_summary, run_display
from src.video_io import FileSource, SyntheticSource


def test_synthetic_source_draws_frames_and_reports_matching_boxes():
    source = SyntheticSource(width=640, height=360)
    frame = source.read()
    assert frame is not None and frame.shape == (360, 640, 3)
    boxes = [item["box"] for item in source.detections()]
    assert len(boxes) == 3
    for x1, y1, x2, y2 in boxes:
        assert 0 <= x1 < x2 <= 640 and 0 <= y1 < y2 <= 360


def test_display_loop_runs_headless_and_reports_honest_numbers():
    settings = load_settings()
    source = SyntheticSource(width=320, height=240)
    engine = GroundTruthEngine({0: "sprite"}, source)
    result = run_display(engine, source, settings, source_label="test", max_frames=12, show_window=False)
    assert result.frames == 12
    assert result.seconds > 0
    assert result.avg_fps > 0
    assert result.peak_objects == 3
    assert result.per_class == {"sprite": 36}
    summary = format_summary(result)
    assert "test" in summary and "Frames" in summary


def test_annotate_frame_changes_pixels_only_where_it_draws():
    settings = load_settings()
    frame = np.zeros((240, 320, 3), np.uint8)
    from src.engine import Detection, FrameStats

    dets = [Detection(box=(40, 40, 120, 160), confidence=0.8, class_id=41, label="cup")]
    annotate_frame(frame, dets, {41: "cup"}, settings, FrameStats(fps=1.0, inference_ms=1.0, count=1),
                   show_legend_panel=False, show_help=False, show_stats=False)
    assert frame.any(), "nothing was drawn"
    assert not frame[220:, :100].any(), "drawing leaked into an untouched corner"


def test_video_file_source_reports_its_size_and_ends():
    import cv2
    import tempfile
    from pathlib import Path

    path = Path(tempfile.mkdtemp()) / "clip.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (64, 48))
    for i in range(6):
        writer.write(np.full((48, 64, 3), i * 30, np.uint8))
    writer.release()
    source = FileSource(str(path))
    frames = 0
    while source.read() is not None:
        frames += 1
    source.release()
    assert frames == 6


def test_missing_video_file_fails_with_a_clear_message():
    with pytest.raises(RuntimeError) as err:
        FileSource("does-not-exist.mp4")
    assert "does-not-exist.mp4" in str(err.value)


def test_cli_help_lists_the_documented_flags():
    text = build_parser().format_help()
    for flag in ("--camera", "--video", "--synthetic", "--record", "--max-frames", "--conf", "--weights"):
        assert flag in text


def test_cli_rejects_every_below_one(capsys):
    assert main(["--synthetic", "--no-window", "--max-frames", "2", "--every", "0"]) == 2


def test_cli_full_headless_run(tmp_path, project_root):
    shot = tmp_path / "shot.png"
    code = main(["--synthetic", "--no-window", "--max-frames", "5", "--screenshot", str(shot)])
    assert code == 0
    assert shot.exists() and shot.stat().st_size > 0
