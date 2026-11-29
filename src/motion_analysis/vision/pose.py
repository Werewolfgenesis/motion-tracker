from __future__ import annotations

from pathlib import Path

import numpy as np

from motion_analysis.config import PoseSettings
from motion_analysis.errors import InferenceFailed
from motion_analysis.vision.keypoints import Keypoint, keypoints_from_dwpose


class WholeBodyPose:
    def __init__(self, settings: PoseSettings, device: str) -> None:
        if settings.adapter != "rtmpose_wholebody":
            raise ValueError(
                "Pose adapter "
                f"{settings.adapter!r} is not registered. Use 'rtmpose_wholebody'."
            )
        if not Path(settings.path).is_file():
            raise InferenceFailed(
                f"Pose weights were not found at {settings.path}. "
                "Run scripts/download_models.py."
            )
        from rtmlib import RTMPose

        self._min_confidence = settings.min_keypoint_confidence
        self._model = RTMPose(
            settings.path,
            model_input_size=(int(settings.input_size[0]), int(settings.input_size[1])),
            to_openpose=False,
            backend="onnxruntime",
            device=device,
        )

    def estimate(self, image: np.ndarray, bbox: tuple[float, float, float, float]) -> dict[str, Keypoint]:
        keypoints, scores = self._model(image, bboxes=[list(bbox)])
        return keypoints_from_dwpose(keypoints[0], scores[0], self._min_confidence)
