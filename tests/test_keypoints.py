import numpy as np

from motion_analysis.vision.keypoints import WHOLEBODY_NAMES, keypoints_from_dwpose


def test_low_confidence_point_is_explicitly_missing():
    points = np.zeros((len(WHOLEBODY_NAMES), 2), dtype=np.float32)
    scores = np.ones(len(WHOLEBODY_NAMES), dtype=np.float32)
    points[15] = (10.0, 20.0)
    scores[15] = 0.1

    named = keypoints_from_dwpose(points, scores, min_confidence=0.3)
    ankle = named["left_ankle"]

    assert ankle.missing is True
    assert ankle.x is None
    assert ankle.y is None
    assert ankle.confidence is None
    assert named["nose"].missing is False
    assert named["nose"].x == 0.0
