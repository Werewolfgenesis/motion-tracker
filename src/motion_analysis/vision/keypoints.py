"""COCO-WholeBody names in the order DWPose emits when to_openpose is false."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from motion_analysis.errors import InferenceFailed

_BODY = (
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
)
_FEET = (
    "left_big_toe",
    "left_small_toe",
    "left_heel",
    "right_big_toe",
    "right_small_toe",
    "right_heel",
)
_FACE = tuple(f"face_{index}" for index in range(68))
_LEFT_HAND = tuple(f"left_hand_{index}" for index in range(21))
_RIGHT_HAND = tuple(f"right_hand_{index}" for index in range(21))

WHOLEBODY_NAMES: tuple[str, ...] = _BODY + _FEET + _FACE + _LEFT_HAND + _RIGHT_HAND

LEG_JOINTS = (
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
)


@dataclass(frozen=True)
class Keypoint:
    name: str
    x: float | None
    y: float | None
    confidence: float | None
    missing: bool


def keypoints_from_dwpose(
    points: np.ndarray,
    scores: np.ndarray,
    min_confidence: float,
) -> dict[str, Keypoint]:
    if points.shape[0] != len(WHOLEBODY_NAMES):
        raise InferenceFailed(
            f"pose model returned {points.shape[0]} keypoints, expected "
            f"{len(WHOLEBODY_NAMES)} for COCO-WholeBody"
        )
    named: dict[str, Keypoint] = {}
    for name, xy, score in zip(WHOLEBODY_NAMES, points, scores, strict=True):
        score_value = float(score)
        x_value = float(xy[0])
        y_value = float(xy[1])
        unreliable = (
            score_value < min_confidence
            or not np.isfinite(x_value)
            or not np.isfinite(y_value)
        )
        if unreliable:
            named[name] = Keypoint(name, None, None, None, True)
        else:
            named[name] = Keypoint(name, x_value, y_value, score_value, False)
    return named
