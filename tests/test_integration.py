from pathlib import Path

import pytest

from motion_analysis.config import load_settings
from motion_analysis.pipeline import AnalysisPipeline


@pytest.mark.integration
def test_downloaded_weights_warm_up():
    settings = load_settings()
    detector = Path(settings.models.detector.path)
    pose = Path(settings.models.pose.path)
    if not detector.is_file() or not pose.is_file():
        pytest.skip("ONNX weights are not downloaded")
    pipeline = AnalysisPipeline(settings)
    pipeline.warmup()
