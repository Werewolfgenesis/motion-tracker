import pytest

from motion_analysis.config import load_settings
from motion_analysis.errors import InferenceFailed
from motion_analysis.providers import rtmlib_device


def test_environment_overrides_provider(monkeypatch):
    monkeypatch.setenv("MOTION__RUNTIME__PROVIDER", "coreml")
    settings = load_settings()
    assert settings.runtime.provider == "coreml"
    assert settings.models.pose.version == "dw-ll_ucoco_384"
    assert settings.models.pose.input_size == (288, 384)


def test_coreml_is_rejected_inside_docker(monkeypatch):
    monkeypatch.setenv("MOTION_IN_DOCKER", "1")
    with pytest.raises(InferenceFailed, match="Core ML"):
        rtmlib_device("coreml")


def test_cuda_reports_a_missing_provider(monkeypatch):
    monkeypatch.setattr(
        "motion_analysis.providers._available_providers",
        lambda: ["CPUExecutionProvider"],
    )
    with pytest.raises(InferenceFailed, match="CUDA"):
        rtmlib_device("cuda")
