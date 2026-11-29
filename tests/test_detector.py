import numpy as np
import pytest

from motion_analysis.vision.detector import YoloXPersonDetector, nms_xyxy


def test_nms_keeps_highest_score_of_overlapping_boxes():
    boxes = np.array(
        [[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]],
        dtype=np.float32,
    )
    scores = np.array([0.9, 0.8, 0.4], dtype=np.float32)

    kept_boxes, kept_scores = nms_xyxy(boxes, scores, nms_thr=0.5, score_thr=0.3)

    assert len(kept_scores) == 2
    assert kept_scores[0] == np.float32(0.9)
    assert kept_boxes[1, 0] == np.float32(50)


def test_missing_detector_weights_are_reported(tmp_path):
    from motion_analysis.config import DetectorSettings
    from motion_analysis.errors import InferenceFailed

    settings = DetectorSettings(
        adapter="yolox",
        version="yolox_l",
        path=str(tmp_path / "missing.onnx"),
        input_size=(640, 640),
    )
    with pytest.raises(InferenceFailed, match="download_models"):
        YoloXPersonDetector(settings, device="cpu")
