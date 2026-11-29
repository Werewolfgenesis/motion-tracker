from __future__ import annotations

from motion_analysis.config import ElementsSettings
from motion_analysis.schemas import Finding
from motion_analysis.sports.rhythmic_gymnastics.split_leap import Pose2DFrame, detect_split_leaps

KNOWN_ELEMENTS = {"split_leap"}


def ensure_known_elements(enabled: list[str]) -> None:
    unknown = [name for name in enabled if name not in KNOWN_ELEMENTS]
    if unknown:
        raise ValueError(f"Unsupported elements: {', '.join(unknown)}")


def analyze_routine(frames: list[Pose2DFrame], settings: ElementsSettings) -> list[Finding]:
    ensure_known_elements(settings.enabled)
    findings: list[Finding] = []
    for name in settings.enabled:
        if name == "split_leap":
            findings.extend(detect_split_leaps(frames, settings.split_leap))
    findings.sort(key=lambda finding: finding.interval_ms.start)
    return findings
