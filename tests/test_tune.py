from __future__ import annotations

from pathlib import Path

from motion_analysis.config import SplitLeapSettings
from motion_analysis.dataset.manifest import LabeledClip, LabeledElement
from motion_analysis.dataset.pose_cache import CachedPoses
from motion_analysis.sports.rhythmic_gymnastics.split_leap import Pose2DFrame
from motion_analysis.tune import ClipData, _score_settings
from motion_analysis.vision.keypoints import LEG_JOINTS, Keypoint


def test_tuning_scores_improve_with_better_thresholds(tmp_path: Path) -> None:
    manifest_path = tmp_path / "labels.yaml"
    positive = ClipData(
        clip=LabeledClip(
            path="clips/positive.mp4",
            split="tune",
            elements=[LabeledElement(type="split_leap", start_ms=300, end_ms=500)],
        ),
        cached=CachedPoses(frames=_leap_frames(spread=160), decoded_frames=9, posed_frames=9),
    )
    negative = ClipData(
        clip=LabeledClip(path="clips/negative.mp4", split="tune", elements=[]),
        cached=CachedPoses(frames=_leap_frames(spread=10), decoded_frames=9, posed_frames=9),
    )
    clips = [positive, negative]

    strict = SplitLeapSettings(min_leg_separation_deg=176)
    tuned = SplitLeapSettings(min_leg_separation_deg=90)
    strict_score = _score_settings(clips, [], ["split_leap"], strict, manifest_path)
    tuned_score = _score_settings(clips, [], ["split_leap"], tuned, manifest_path)

    assert strict_score.tune[0] < tuned_score.tune[0]
    assert strict_score.tune[3] < tuned_score.tune[3]
    assert strict_score.tune[5] > tuned_score.tune[5]


def _leap_frames(spread: float) -> list[Pose2DFrame]:
    standing = [
        _pose(0, 300, 400, 10),
        _pose(100, 300, 400, 10),
        _pose(200, 300, 400, 10),
    ]
    airborne = [
        _pose(300, 250, 360, spread),
        _pose(400, 200, 210, spread),
        _pose(500, 250, 360, spread),
    ]
    landing = [
        _pose(600, 300, 400, 10),
        _pose(700, 300, 400, 10),
        _pose(800, 300, 400, 10),
    ]
    return standing + airborne + landing


def _pose(time_ms: int, hip_y: float, ankle_y: float, spread: float) -> Pose2DFrame:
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
        keypoints[name] = Keypoint(name, x_value, y_value, 0.95, False)
    return Pose2DFrame(
        time_ms=time_ms,
        track_id=1,
        frame_width=640,
        frame_height=480,
        keypoints=keypoints,
        tracking_uncertain=False,
        posed=True,
    )

