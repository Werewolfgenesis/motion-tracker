from __future__ import annotations

from pathlib import Path

import pytest

from motion_analysis.dataset.manifest import LabeledClip, LabeledElement
from motion_analysis.dataset.scoring import aggregate_scores, interval_iou, score_clip
from motion_analysis.schemas import Evidence, Finding, IntervalMs, Measurement, Phase


def test_score_clip_counts_tp_fp_fn_and_angle_error() -> None:
    clip = LabeledClip(
        path="clips/one.mp4",
        split="tune",
        elements=[
            LabeledElement(
                type="split_leap",
                start_ms=300,
                end_ms=500,
                reference_split_angle_deg=170,
            )
        ],
    )
    findings = [
        _finding(320, 510, angle=166, review=False),
        _finding(700, 900, angle=120, review=True),
    ]

    score = score_clip(clip, findings, Path("dataset/labels.yaml"))

    assert score.true_positives == 1
    assert score.false_positives_count == 1
    assert score.false_negatives == 0
    assert score.precision == pytest.approx(0.5)
    assert score.recall == pytest.approx(1.0)
    assert score.f1 == pytest.approx(2 / 3)
    assert score.mean_abs_angle_error_deg == pytest.approx(4.0)
    assert score.review_rate == pytest.approx(0.5)


def test_score_clip_handles_negative_examples() -> None:
    clip = LabeledClip(path="clips/no_element.mp4", split="holdout", elements=[])
    findings = [_finding(100, 200, angle=150, review=False)]

    score = score_clip(clip, findings, Path("dataset/labels.yaml"))

    assert score.true_positives == 0
    assert score.false_positives_count == 1
    assert score.false_negatives == 0
    assert score.f1 == 0


def test_interval_iou_overlap() -> None:
    left = IntervalMs(start=100, end=200)
    right = IntervalMs(start=150, end=250)
    assert interval_iou(left, right) == pytest.approx(50 / 150)


def test_aggregate_scores_combines_metrics() -> None:
    clip_a = LabeledClip(
        path="clips/a.mp4",
        split="tune",
        elements=[LabeledElement(type="split_leap", start_ms=300, end_ms=500)],
    )
    clip_b = LabeledClip(path="clips/b.mp4", split="tune", elements=[])
    score_a = score_clip(clip_a, [_finding(300, 500, angle=160, review=False)], Path("dataset/labels.yaml"))
    score_b = score_clip(clip_b, [_finding(600, 700, angle=140, review=True)], Path("dataset/labels.yaml"))

    aggregate = aggregate_scores("tune", [score_a, score_b])

    assert aggregate.true_positives == 1
    assert aggregate.false_positives == 1
    assert aggregate.false_negatives == 0
    assert aggregate.precision == pytest.approx(0.5)
    assert aggregate.recall == pytest.approx(1.0)
    assert aggregate.review_rate == pytest.approx(0.5)


def _finding(start: int, end: int, angle: float, review: bool) -> Finding:
    interval = IntervalMs(start=start, end=end)
    return Finding(
        element_type="split_leap",
        interval_ms=interval,
        phase=Phase(type="airborne", interval_ms=interval),
        measurements=[
            Measurement(
                type="peak_projected_split_angle",
                value=angle,
                unit="deg",
                time_ms=(start + end) // 2,
            )
        ],
        evidence=Evidence(frame_time_ms=(start + end) // 2, clip_interval_ms=interval),
        review_required=review,
    )

