import numpy as np

from motion_analysis.config import TrackerSettings
from motion_analysis.vision.subject import FrameTracks, TrackPoint, select_subject
from motion_analysis.vision.tracker import build_tracker, update_tracks


def _frame(index: int, tracks: list[TrackPoint]) -> FrameTracks:
    return FrameTracks(index=index, time_ms=index * 33, width=640, height=480, tracks=tracks)


def _box(track_id: int, x: float, width: float = 80, height: float = 200) -> TrackPoint:
    return TrackPoint(track_id, (x, 40, x + width, 40 + height), 0.9)


def test_subject_selection_prefers_the_moving_track():
    frames = []
    for index in range(10):
        gymnast = _box(1, 100 + index * 15, width=120, height=280)
        bystander = _box(2, 500, width=40, height=80) if index < 2 else None
        tracks = [gymnast] if bystander is None else [gymnast, bystander]
        frames.append(_frame(index, tracks))

    selection = select_subject(frames, min_presence_ratio=0.2, ambiguity_iou=0.3)

    assert selection.track_id == 1
    assert selection.decoded_frames == 10
    assert 0 not in selection.uncertain_indexes


def test_overlapping_track_marks_the_frame_uncertain():
    frames = [
        _frame(0, [_box(1, 100), _box(2, 110)]),
        _frame(1, [_box(1, 140)]),
        _frame(2, [_box(1, 180)]),
        _frame(3, [_box(1, 220)]),
        _frame(4, [_box(1, 260)]),
    ]

    selection = select_subject(frames, min_presence_ratio=0.2, ambiguity_iou=0.3)

    assert selection.track_id == 1
    assert 0 in selection.uncertain_indexes
    assert 1 not in selection.uncertain_indexes


def test_tracker_accepts_an_empty_frame():
    tracker = build_tracker(TrackerSettings(version="bytetrack"), frame_rate=30)
    assert update_tracks(tracker, np.zeros((0, 4)), np.zeros((0,))) == []
