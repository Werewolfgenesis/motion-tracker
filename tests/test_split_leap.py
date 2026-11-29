import pytest

from motion_analysis.config import SplitLeapSettings
from motion_analysis.sports.rhythmic_gymnastics.split_leap import (
    Pose2DFrame,
    detect_split_leaps,
    projected_split_angle,
)
from motion_analysis.vision.keypoints import LEG_JOINTS, Keypoint


def test_projected_split_angle_is_wide_when_the_legs_oppose():
    angle = projected_split_angle((190, 200), (40, 210), (210, 200), (360, 210))
    assert angle == pytest.approx(172.4, abs=0.2)


def test_split_leap_reports_the_airborne_peak():
    findings = detect_split_leaps(_leap_frames(), SplitLeapSettings())

    assert len(findings) == 1
    finding = findings[0]
    assert finding.element_type == "split_leap"
    assert finding.interval_ms.start == 300
    assert finding.interval_ms.end == 500
    assert finding.phase.type == "airborne"
    assert finding.phase.interval_ms.start == 300
    assert finding.measurements[0].type == "peak_projected_split_angle"
    assert finding.measurements[0].unit == "deg"
    assert finding.measurements[0].time_ms == 400
    assert finding.measurements[0].value == pytest.approx(172.4, abs=0.2)
    assert finding.evidence.frame_time_ms == 400
    assert finding.review_required is False


def test_legs_together_in_the_air_are_not_a_split_leap():
    frames = _leap_frames()
    for frame in frames:
        if frame.time_ms in {300, 400, 500}:
            frame.keypoints["left_ankle"] = Keypoint("left_ankle", 190, frame.keypoints["left_ankle"].y, 0.95, False)
            frame.keypoints["right_ankle"] = Keypoint("right_ankle", 210, frame.keypoints["right_ankle"].y, 0.95, False)
    assert detect_split_leaps(frames, SplitLeapSettings()) == []


def test_uncertain_gap_inside_the_leap_requires_review():
    frames = _leap_frames()
    frames.insert(4, _pose(350, 220, 300, 160, 0.95, uncertain=True, posed=False))

    findings = detect_split_leaps(frames, SplitLeapSettings())

    assert len(findings) == 1
    assert findings[0].review_required is True


def test_low_joint_confidence_requires_review():
    frames = _leap_frames(confidence=0.2)
    findings = detect_split_leaps(frames, SplitLeapSettings())

    assert len(findings) == 1
    assert findings[0].review_required is True
    assert findings[0].measurements[0].value > 90


def test_short_legs_require_review():
    frames = _leap_frames()
    peak = next(frame for frame in frames if frame.time_ms == 400)
    peak.keypoints["left_ankle"] = Keypoint("left_ankle", 185, 205, 0.95, False)
    peak.keypoints["right_ankle"] = Keypoint("right_ankle", 215, 205, 0.95, False)

    findings = detect_split_leaps(frames, SplitLeapSettings())

    assert len(findings) == 1
    assert findings[0].review_required is True


def _leap_frames(confidence: float = 0.95) -> list[Pose2DFrame]:
    standing = [
        _pose(0, 300, 400, 10, confidence),
        _pose(100, 300, 400, 10, confidence),
        _pose(200, 300, 400, 10, confidence),
    ]
    airborne = [
        _pose(300, 250, 360, 70, confidence),
        _pose(400, 200, 210, 160, confidence),
        _pose(500, 250, 360, 70, confidence),
    ]
    landing = [
        _pose(600, 300, 400, 10, confidence),
        _pose(700, 300, 400, 10, confidence),
        _pose(800, 300, 400, 10, confidence),
    ]
    return standing + airborne + landing


def _pose(
    time_ms: int,
    hip_y: float,
    ankle_y: float,
    spread: float,
    confidence: float,
    uncertain: bool = False,
    posed: bool = True,
) -> Pose2DFrame:
    knee_y = (hip_y + ankle_y) / 2
    left_ankle_x = 200 - spread
    right_ankle_x = 200 + spread
    coords = {
        "left_hip": (190, hip_y),
        "right_hip": (210, hip_y),
        "left_knee": (190, knee_y),
        "right_knee": (210, knee_y),
        "left_ankle": (left_ankle_x, ankle_y),
        "right_ankle": (right_ankle_x, ankle_y),
    }
    keypoints = {}
    for name in LEG_JOINTS:
        x_value, y_value = coords[name]
        keypoints[name] = Keypoint(name, x_value, y_value, confidence, False)
    if not posed:
        keypoints = {}
    return Pose2DFrame(
        time_ms=time_ms,
        track_id=1,
        frame_width=640,
        frame_height=480,
        keypoints=keypoints,
        tracking_uncertain=uncertain,
        posed=posed,
    )
