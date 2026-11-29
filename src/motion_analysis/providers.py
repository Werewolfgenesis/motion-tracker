"""Map runtime.provider onto the ONNX Runtime execution provider rtmlib understands."""

from __future__ import annotations

import os
from pathlib import Path

from motion_analysis.errors import InferenceFailed


def running_in_docker() -> bool:
    if os.environ.get("MOTION_IN_DOCKER") == "1":
        return True
    return Path("/.dockerenv").exists()


def rtmlib_device(provider: str) -> str:
    """Return the rtmlib device name for a configured provider.

    rtmlib calls ONNX Runtime's Core ML provider `mps`. CUDA and CPU keep their names.
    Core ML is refused inside Docker, where that provider cannot run.
    """

    if provider == "cpu":
        return "cpu"
    if provider == "coreml" and running_in_docker():
        raise InferenceFailed(
            "Core ML is unavailable inside Docker. Run Python directly on macOS "
            "with runtime.provider set to coreml."
        )

    available = _available_providers()
    if provider == "coreml":
        if "CoreMLExecutionProvider" not in available:
            raise InferenceFailed(
                "Core ML execution provider is not available in this ONNX Runtime build."
            )
        return "mps"

    if provider == "cuda":
        if "CUDAExecutionProvider" not in available:
            raise InferenceFailed(
                "CUDA execution provider is not available. This version ships the CPU "
                "image only; add the CUDA target before selecting runtime.provider=cuda."
            )
        return "cuda"

    raise InferenceFailed(f"Unknown ONNX Runtime provider: {provider}")


def _available_providers() -> list[str]:
    import onnxruntime

    return list(onnxruntime.get_available_providers())
