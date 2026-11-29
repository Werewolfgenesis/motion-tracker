"""Find a split leap from an airborne phase, then measure the projected split angle."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from motion_analysis.config import SplitLeapSettings
from motion_analysis.schemas import Evidence, Finding, IntervalMs, Measurement, Phase
from motion_analysis.vision.keypoints import LEG_JOINTS, Keypoint


@dataclass
class Pose2DFrame:
    time_ms: int
    track_id: int | None
    frame_width: int
    frame_height: int
    keypoints: dict[str, Keypoint]
    tracking_uncertain: bool
    posed: bool


def detect_split_leaps(frames: list[Pose2DFrame], settings: SplitLeapSettings) -> list[Finding]:
    floor_y, clearance = _floor_and_clearance(frames, settings)
    if floor_y is None:
        return []

    findings: list[Finding] = []
    for run in _airborne_runs(frames, floor_y, clearance, settings.max_gap_ms):
        posed = [frame for frame in run if frame.posed and _is_airborne(frame, floor_y, clearance)]
        if len(posed) < 3:
            continue
        start = posed[0].time_ms
        end = posed[-1].time_ms
        if end - start < settings.min_airborne_ms:
            continue
        hip_heights = [_point(frame, "left_hip", "right_hip") for frame in posed]
        hip_ys = [height for height in hip_heights if height is not None]
        if not _rises_and_falls([value[1] for value in hip_ys]):
            continue
        peak = _peak_split(posed)
        if peak is None or peak[0] < settings.min_leg_separation_deg:
            continue
        angle, frame = peak
        review = _needs_review(frames, frame, start, end, settings)
        interval = IntervalMs(start=start, end=end)
        findings.append(
            Finding(
                element_type="split_leap",
                interval_ms=interval,
                phase=Phase(type="airborne", interval_ms=interval),
                measurements=[
                    Measurement(
                        type="peak_projected_split_angle",
                        value=round(angle, 1),
                        unit="deg",
                        time_ms=frame.time_ms,
                    )
                ],
                evidence=Evidence(frame_time_ms=frame.time_ms, clip_interval_ms=interval),
                review_required=review,
            )
        )
    return findings


def projected_split_angle(
    left_hip: tuple[float, float],
    left_ankle: tuple[float, float],
    right_hip: tuple[float, float],
    right_ankle: tuple[float, float],
) -> float | None:
    """Angle, in degrees, between the two hip-to-ankle vectors in the image plane."""

    left = np.subtract(left_ankle, left_hip)
    right = np.subtract(right_ankle, right_hip)
    left_length = float(np.linalg.norm(left))
    right_length = float(np.linalg.norm(right))
    if left_length == 0 or right_length == 0:
        return None
    cosine = float(np.dot(left, right) / (left_length * right_length))
    cosine = max(-1.0, min(1.0, cosine))
    return math.degrees(math.acos(cosine))


def _floor_and_clearance(
    frames: list[Pose2DFrame],
    settings: SplitLeapSettings,
) -> tuple[float | None, float]:
    ankle_ys: list[float] = []
    leg_lengths: list[float] = []
    for frame in frames:
        ankles = _both(frame, "left_ankle", "right_ankle")
        if ankles is None:
            continue
        ankle_ys.append(max(ankles[0][1], ankles[1][1]))
        length = _mean_leg_length(frame)
        if length is not None:
            leg_lengths.append(length)
    if not ankle_ys:
        return None, settings.min_clearance_px
    floor_y = _percentile(ankle_ys, settings.floor_percentile)
    median_leg = _percentile(leg_lengths, 50) if leg_lengths else 0.0
    clearance = max(settings.min_clearance_px, settings.airborne_clearance_ratio * median_leg)
    return floor_y, clearance


def _airborne_runs(
    frames: list[Pose2DFrame],
    floor_y: float,
    clearance: float,
    max_gap_ms: int,
) -> list[list[Pose2DFrame]]:
    runs: list[list[Pose2DFrame]] = []
    current: list[Pose2DFrame] = []
    pending_gap: list[Pose2DFrame] = []
    for frame in frames:
        if _is_airborne(frame, floor_y, clearance):
            current.extend(pending_gap)
            pending_gap = []
            current.append(frame)
            continue
        if not current:
            continue
        gap_ms = frame.time_ms - current[-1].time_ms
        if gap_ms <= max_gap_ms:
            pending_gap.append(frame)
            continue
        runs.append(current)
        current = []
        pending_gap = []
    if current:
        runs.append(current)
    return runs


def _is_airborne(frame: Pose2DFrame, floor_y: float, clearance: float) -> bool:
    if not frame.posed:
        return False
    ankles = _both(frame, "left_ankle", "right_ankle")
    if ankles is None:
        return False
    limit = floor_y - clearance
    return ankles[0][1] < limit and ankles[1][1] < limit


def _peak_split(frames: list[Pose2DFrame]) -> tuple[float, Pose2DFrame] | None:
    best: tuple[float, Pose2DFrame] | None = None
    for frame in frames:
        angle = _frame_angle(frame)
        if angle is None:
            continue
        if best is None or angle > best[0]:
            best = (angle, frame)
    return best


def _frame_angle(frame: Pose2DFrame) -> float | None:
    left_hip = _xy(frame, "left_hip")
    right_hip = _xy(frame, "right_hip")
    left_ankle = _xy(frame, "left_ankle")
    right_ankle = _xy(frame, "right_ankle")
    if None in {left_hip, right_hip, left_ankle, right_ankle}:
        return None
    return projected_split_angle(left_hip, left_ankle, right_hip, right_ankle)


def _needs_review(
    frames: list[Pose2DFrame],
    peak: Pose2DFrame,
    start: int,
    end: int,
    settings: SplitLeapSettings,
) -> bool:
    if any(frame.tracking_uncertain and start <= frame.time_ms <= end for frame in frames):
        return True
    for name in LEG_JOINTS:
        point = peak.keypoints.get(name)
        if point is None or point.missing or point.confidence is None:
            return True
        if point.confidence < settings.review_confidence:
            return True
    for side in ("left", "right"):
        length = _leg_length(peak, side)
        if length is None or length < settings.min_leg_length_px:
            return True
    return False


def _rises_and_falls(hip_ys: list[float]) -> bool:
    if len(hip_ys) < 3:
        return False
    peak_index = min(range(len(hip_ys)), key=lambda index: hip_ys[index])
    if peak_index in {0, len(hip_ys) - 1}:
        return False
    return hip_ys[0] > hip_ys[peak_index] and hip_ys[-1] > hip_ys[peak_index]


def _point(frame: Pose2DFrame, left_name: str, right_name: str) -> tuple[float, float] | None:
    pair = _both(frame, left_name, right_name)
    if pair is None:
        return None
    return ((pair[0][0] + pair[1][0]) / 2, (pair[0][1] + pair[1][1]) / 2)


def _both(
    frame: Pose2DFrame,
    left_name: str,
    right_name: str,
) -> tuple[tuple[float, float], tuple[float, float]] | None:
    left = _xy(frame, left_name)
    right = _xy(frame, right_name)
    if left is None or right is None:
        return None
    return left, right


def _xy(frame: Pose2DFrame, name: str) -> tuple[float, float] | None:
    point = frame.keypoints.get(name)
    if point is None or point.missing or point.x is None or point.y is None:
        return None
    return point.x, point.y


def _mean_leg_length(frame: Pose2DFrame) -> float | None:
    lengths = [length for side in ("left", "right") if (length := _leg_length(frame, side)) is not None]
    if not lengths:
        return None
    return sum(lengths) / len(lengths)


def _leg_length(frame: Pose2DFrame, side: str) -> float | None:
    hip = _xy(frame, f"{side}_hip")
    ankle = _xy(frame, f"{side}_ankle")
    if hip is None or ankle is None:
        return None
    return float(math.hypot(ankle[0] - hip[0], ankle[1] - hip[1]))


def _percentile(values: list[float], percentile: float) -> float:
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * percentile / 100
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return ordered[low]
    weight = rank - low
    return ordered[low] * (1 - weight) + ordered[high] * weight
