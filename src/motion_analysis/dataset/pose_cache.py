from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from motion_analysis.config import Settings
from motion_analysis.sports.rhythmic_gymnastics.split_leap import Pose2DFrame
from motion_analysis.vision.keypoints import Keypoint


@dataclass(frozen=True)
class PoseCacheKey:
    video_sha256: str
    detector_version: str
    detector_sha256: str
    pose_version: str
    pose_sha256: str
    frame_stride: int

    def digest(self) -> str:
        raw = (
            f"{self.video_sha256}|{self.detector_version}|{self.detector_sha256}|"
            f"{self.pose_version}|{self.pose_sha256}|{self.frame_stride}"
        )
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class CachedPoses:
    frames: list[Pose2DFrame]
    decoded_frames: int
    posed_frames: int


def build_cache_key(video_path: Path, settings: Settings) -> PoseCacheKey:
    return PoseCacheKey(
        video_sha256=file_sha256(video_path),
        detector_version=settings.models.detector.version,
        detector_sha256=settings.models.detector.sha256 or "",
        pose_version=settings.models.pose.version,
        pose_sha256=settings.models.pose.sha256 or "",
        frame_stride=settings.video.frame_stride,
    )


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


class PoseCache:
    def __init__(self, root: Path) -> None:
        self._root = root

    def load(self, key: PoseCacheKey) -> CachedPoses | None:
        cache_path = self._cache_path(key)
        if not cache_path.is_file():
            return None
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
        frames = [_frame_from_payload(item) for item in payload["frames"]]
        return CachedPoses(
            frames=frames,
            decoded_frames=int(payload["decoded_frames"]),
            posed_frames=int(payload["posed_frames"]),
        )

    def save(self, key: PoseCacheKey, cached: CachedPoses) -> Path:
        cache_path = self._cache_path(key)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "decoded_frames": cached.decoded_frames,
            "posed_frames": cached.posed_frames,
            "frames": [_frame_to_payload(frame) for frame in cached.frames],
        }
        cache_path.write_text(
            json.dumps(payload, ensure_ascii=True, sort_keys=True),
            encoding="utf-8",
        )
        return cache_path

    def _cache_path(self, key: PoseCacheKey) -> Path:
        return self._root / f"{key.digest()}.json"


def _frame_to_payload(frame: Pose2DFrame) -> dict:
    return {
        "time_ms": frame.time_ms,
        "track_id": frame.track_id,
        "frame_width": frame.frame_width,
        "frame_height": frame.frame_height,
        "tracking_uncertain": frame.tracking_uncertain,
        "posed": frame.posed,
        "keypoints": {
            name: {
                "name": keypoint.name,
                "x": keypoint.x,
                "y": keypoint.y,
                "confidence": keypoint.confidence,
                "missing": keypoint.missing,
            }
            for name, keypoint in frame.keypoints.items()
        },
    }


def _frame_from_payload(payload: dict) -> Pose2DFrame:
    keypoints = {
        name: Keypoint(
            name=value["name"],
            x=value["x"],
            y=value["y"],
            confidence=value["confidence"],
            missing=bool(value["missing"]),
        )
        for name, value in payload["keypoints"].items()
    }
    return Pose2DFrame(
        time_ms=int(payload["time_ms"]),
        track_id=payload["track_id"],
        frame_width=int(payload["frame_width"]),
        frame_height=int(payload["frame_height"]),
        keypoints=keypoints,
        tracking_uncertain=bool(payload["tracking_uncertain"]),
        posed=bool(payload["posed"]),
    )

