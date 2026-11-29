from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from motion_analysis.vision.detector import iou_xyxy


@dataclass(frozen=True)
class TrackPoint:
    track_id: int
    xyxy: tuple[float, float, float, float]
    confidence: float


@dataclass
class FrameTracks:
    index: int
    time_ms: int
    width: int
    height: int
    tracks: list[TrackPoint]


@dataclass
class SubjectSelection:
    track_id: int | None
    boxes_by_index: dict[int, tuple[float, float, float, float]]
    uncertain_indexes: set[int]
    decoded_frames: int


def select_subject(frames: list[FrameTracks], min_presence_ratio: float, ambiguity_iou: float) -> SubjectSelection:
    """Pick the gymnast by presence, motion, and box size. Overlaps and gaps are uncertain."""

    decoded = len(frames)
    if decoded == 0:
        return SubjectSelection(None, {}, set(), 0)

    grouped: dict[int, list[tuple[int, TrackPoint]]] = {}
    for frame in frames:
        for track in frame.tracks:
            grouped.setdefault(track.track_id, []).append((frame.index, track))

    candidates: list[tuple[int, float, float, float]] = []
    for track_id, observations in grouped.items():
        presence = len(observations) / decoded
        if presence < min_presence_ratio:
            continue
        ordered = [point for _, point in sorted(observations, key=lambda item: item[0])]
        motion = 0.0
        for previous, current in zip(ordered, ordered[1:]):
            motion += _center_distance(previous.xyxy, current.xyxy)
        area = sum(_area(point.xyxy) for point in ordered) / len(ordered)
        candidates.append((track_id, presence, motion, area))

    if not candidates:
        return SubjectSelection(None, {}, {frame.index for frame in frames}, decoded)

    max_motion = max(item[2] for item in candidates) or 1.0
    max_area = max(item[3] for item in candidates) or 1.0
    scored = [
        (
            track_id,
            presence * (1.0 + motion / max_motion) * (area / max_area),
        )
        for track_id, presence, motion, area in candidates
    ]
    track_id = max(scored, key=lambda item: item[1])[0]
    by_index = {
        index: point.xyxy
        for index, point in grouped[track_id]
    }
    uncertain: set[int] = set()
    present = set(by_index)
    for frame in frames:
        if frame.index not in present:
            uncertain.add(frame.index)
            continue
        selected = np.asarray(by_index[frame.index], dtype=np.float32)
        for track in frame.tracks:
            if track.track_id == track_id:
                continue
            if iou_xyxy(selected, np.asarray(track.xyxy, dtype=np.float32)) > ambiguity_iou:
                uncertain.add(frame.index)
                break
    return SubjectSelection(track_id, by_index, uncertain, decoded)


def _center_distance(first: tuple[float, float, float, float], second: tuple[float, float, float, float]) -> float:
    ax = (first[0] + first[2]) / 2
    ay = (first[1] + first[3]) / 2
    bx = (second[0] + second[2]) / 2
    by = (second[1] + second[3]) / 2
    return float(np.hypot(ax - bx, ay - by))


def _area(xyxy: tuple[float, float, float, float]) -> float:
    return max(0.0, xyxy[2] - xyxy[0]) * max(0.0, xyxy[3] - xyxy[1])

