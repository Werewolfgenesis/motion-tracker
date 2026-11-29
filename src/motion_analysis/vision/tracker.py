from __future__ import annotations

import numpy as np

from motion_analysis.config import TrackerSettings
from motion_analysis.vision.subject import TrackPoint


def build_tracker(settings: TrackerSettings, frame_rate: int):
    import supervision as sv

    return sv.ByteTrack(
        track_activation_threshold=settings.track_activation_threshold,
        lost_track_buffer=settings.lost_track_buffer,
        minimum_matching_threshold=settings.minimum_matching_threshold,
        frame_rate=max(1, int(frame_rate)),
    )


def update_tracks(tracker, boxes: np.ndarray, scores: np.ndarray) -> list[TrackPoint]:
    import supervision as sv

    if len(boxes) == 0:
        detections = sv.Detections.empty()
    else:
        detections = sv.Detections(
            xyxy=np.asarray(boxes, dtype=np.float32),
            confidence=np.asarray(scores, dtype=np.float32),
        )
    tracked = tracker.update_with_detections(detections)
    if tracked.tracker_id is None or len(tracked) == 0:
        return []
    points: list[TrackPoint] = []
    confidences = tracked.confidence if tracked.confidence is not None else np.ones(len(tracked))
    for xyxy, confidence, track_id in zip(tracked.xyxy, confidences, tracked.tracker_id, strict=True):
        points.append(
            TrackPoint(
                track_id=int(track_id),
                xyxy=(float(xyxy[0]), float(xyxy[1]), float(xyxy[2]), float(xyxy[3])),
                confidence=float(confidence),
            )
        )
    return points
