from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from motion_analysis.config import Settings
from motion_analysis.providers import rtmlib_device
from motion_analysis.schemas import Finding
from motion_analysis.sports.rhythmic_gymnastics.analyze import analyze_routine, ensure_known_elements
from motion_analysis.sports.rhythmic_gymnastics.split_leap import Pose2DFrame
from motion_analysis.video.frames import DecodeStats, iter_frames
from motion_analysis.vision.detector import YoloXPersonDetector
from motion_analysis.vision.pose import WholeBodyPose
from motion_analysis.vision.subject import FrameTracks, select_subject
from motion_analysis.vision.tracker import build_tracker, update_tracks

logger = logging.getLogger(__name__)


@dataclass
class PipelineResult:
    findings: list[Finding]
    decoded_frames: int
    posed_frames: int


class AnalysisPipeline:
    def __init__(self, settings: Settings) -> None:
        ensure_known_elements(settings.elements.enabled)
        self._settings = settings
        threads = settings.runtime.intra_op_threads
        if threads > 0:
            os.environ["OMP_NUM_THREADS"] = str(threads)
        device = rtmlib_device(settings.runtime.provider)
        self._detector = YoloXPersonDetector(settings.models.detector, device)
        self._pose = WholeBodyPose(settings.models.pose, device)

    def warmup(self) -> None:
        """Run one inference so a Core ML compile is not included in the timed section."""

        blank = np.zeros((480, 640, 3), dtype=np.uint8)
        self._detector.detect(blank)
        self._pose.estimate(blank, (160, 40, 480, 440))

    def analyze_path(self, path: Path) -> PipelineResult:
        poses, decoded_frames, posed_frames = self.extract_poses(path)
        findings = analyze_routine(poses, self._settings.elements)
        logger.info(
            "analysis decoded=%s posed=%s findings=%s",
            decoded_frames,
            posed_frames,
            len(findings),
        )
        return PipelineResult(findings, decoded_frames, posed_frames)

    def extract_poses(self, path: Path) -> tuple[list[Pose2DFrame], int, int]:
        """Decode one video and return pose frames plus decode/pose counters."""

        observations, decoded_frames = self._track(path)
        selection = select_subject(
            observations,
            self._settings.subject.min_presence_ratio,
            self._settings.subject.ambiguity_iou,
        )
        poses, posed_frames = self._pose_selected(path, selection)
        return poses, decoded_frames, posed_frames

    def _track(self, path: Path) -> tuple[list[FrameTracks], int]:
        stats = DecodeStats()
        tracker = build_tracker(
            self._settings.models.tracker,
            self._settings.models.tracker.frame_rate,
        )
        observations: list[FrameTracks] = []
        for decoded in iter_frames(path, self._settings.video.frame_stride, stats):
            boxes, scores = self._detector.detect(decoded.image)
            observations.append(
                FrameTracks(
                    index=decoded.index,
                    time_ms=decoded.time_ms,
                    width=int(decoded.image.shape[1]),
                    height=int(decoded.image.shape[0]),
                    tracks=update_tracks(tracker, boxes, scores),
                )
            )
        return observations, stats.decoded_frames

    def _pose_selected(self, path: Path, selection) -> tuple[list[Pose2DFrame], int]:
        reliable = {
            index: box
            for index, box in selection.boxes_by_index.items()
            if index not in selection.uncertain_indexes
        }
        stats = DecodeStats()
        frames: list[Pose2DFrame] = []
        posed_frames = 0
        for decoded in iter_frames(path, self._settings.video.frame_stride, stats):
            box = reliable.get(decoded.index)
            uncertain = (
                selection.track_id is None or decoded.index in selection.uncertain_indexes
            )
            keypoints = {}
            posed = False
            if box is not None:
                keypoints = self._pose.estimate(decoded.image, box)
                posed = True
                posed_frames += 1
            frames.append(
                Pose2DFrame(
                    time_ms=decoded.time_ms,
                    track_id=selection.track_id,
                    frame_width=int(decoded.image.shape[1]),
                    frame_height=int(decoded.image.shape[0]),
                    keypoints=keypoints,
                    tracking_uncertain=uncertain,
                    posed=posed,
                )
            )
        return frames, posed_frames
