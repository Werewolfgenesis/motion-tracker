from __future__ import annotations

from pathlib import Path

from motion_analysis.config import Settings
from motion_analysis.dataset.pose_cache import CachedPoses, PoseCache, build_cache_key
from motion_analysis.sports.rhythmic_gymnastics.split_leap import Pose2DFrame
from motion_analysis.vision.keypoints import Keypoint


def test_pose_cache_roundtrip(tmp_path: Path) -> None:
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"video-bytes")
    cache = PoseCache(tmp_path / ".cache")
    settings = _settings(detector_version="yolox_l")
    key = build_cache_key(video, settings)
    frames = [_frame(100), _frame(200)]
    original = CachedPoses(frames=frames, decoded_frames=2, posed_frames=2)

    cache.save(key, original)
    loaded = cache.load(key)

    assert loaded is not None
    assert loaded.decoded_frames == 2
    assert loaded.posed_frames == 2
    assert [frame.time_ms for frame in loaded.frames] == [100, 200]
    assert loaded.frames[0].keypoints["left_hip"].confidence == 0.95


def test_cache_key_changes_when_model_version_changes(tmp_path: Path) -> None:
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"video-bytes")
    settings_a = _settings(detector_version="v1")
    settings_b = _settings(detector_version="v2")

    key_a = build_cache_key(video, settings_a)
    key_b = build_cache_key(video, settings_b)

    assert key_a.digest() != key_b.digest()


def _settings(detector_version: str) -> Settings:
    return Settings.model_validate(
        {
            "models": {
                "detector": {
                    "adapter": "yolox",
                    "version": detector_version,
                    "path": "models/detector.onnx",
                    "sha256": "detector-sha",
                    "input_size": [640, 640],
                },
                "tracker": {
                    "version": "bytetrack",
                },
                "pose": {
                    "adapter": "rtmpose_wholebody",
                    "version": "pose-v1",
                    "path": "models/pose.onnx",
                    "sha256": "pose-sha",
                    "input_size": [288, 384],
                },
            },
            "callback": {
                "url": "http://localhost/callback",
            },
        }
    )


def _frame(time_ms: int) -> Pose2DFrame:
    keypoints = {
        "left_hip": Keypoint("left_hip", 100.0, 100.0, 0.95, False),
        "right_hip": Keypoint("right_hip", 120.0, 100.0, 0.95, False),
    }
    return Pose2DFrame(
        time_ms=time_ms,
        track_id=1,
        frame_width=640,
        frame_height=480,
        keypoints=keypoints,
        tracking_uncertain=False,
        posed=True,
    )

