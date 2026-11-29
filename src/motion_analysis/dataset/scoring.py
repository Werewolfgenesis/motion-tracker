from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from motion_analysis.dataset.manifest import LabeledClip, LabeledElement
from motion_analysis.schemas import Finding, IntervalMs


@dataclass(frozen=True)
class MatchResult:
    expected: LabeledElement
    finding: Finding | None
    iou: float | None
    angle_error_deg: float | None


@dataclass(frozen=True)
class ClipScore:
    clip_path: Path
    split: str
    matches: list[MatchResult]
    false_positives: list[Finding]
    true_positives: int
    false_positives_count: int
    false_negatives: int
    precision: float
    recall: float
    f1: float
    mean_abs_angle_error_deg: float | None
    review_rate: float


@dataclass(frozen=True)
class AggregateScore:
    split: str
    clip_count: int
    true_positives: int
    false_positives: int
    false_negatives: int
    precision: float
    recall: float
    f1: float
    mean_abs_angle_error_deg: float | None
    review_rate: float


def score_clip(
    clip: LabeledClip,
    findings: list[Finding],
    manifest_path: Path,
    iou_threshold: float = 0.3,
) -> ClipScore:
    unmatched = set(range(len(findings)))
    matches: list[MatchResult] = []
    angle_errors: list[float] = []

    for expected in clip.elements:
        best_index = None
        best_iou = -1.0
        for index in sorted(unmatched):
            finding = findings[index]
            if finding.element_type != expected.type:
                continue
            if expected.start_ms is None or expected.end_ms is None:
                best_index = index
                best_iou = 1.0
                break
            overlap = interval_iou(
                IntervalMs(start=expected.start_ms, end=expected.end_ms),
                finding.interval_ms,
            )
            if overlap > best_iou:
                best_index = index
                best_iou = overlap
        if best_index is None:
            matches.append(MatchResult(expected=expected, finding=None, iou=None, angle_error_deg=None))
            continue

        if expected.start_ms is not None and expected.end_ms is not None and best_iou < iou_threshold:
            matches.append(MatchResult(expected=expected, finding=None, iou=best_iou, angle_error_deg=None))
            continue

        unmatched.remove(best_index)
        matched_finding = findings[best_index]
        angle_error = _angle_error(expected, matched_finding)
        if angle_error is not None:
            angle_errors.append(angle_error)
        matches.append(
            MatchResult(
                expected=expected,
                finding=matched_finding,
                iou=best_iou,
                angle_error_deg=angle_error,
            )
        )

    true_positives = sum(1 for match in matches if match.finding is not None)
    false_negatives = len(matches) - true_positives
    false_positives = [findings[index] for index in sorted(unmatched)]
    false_positives_count = len(false_positives)
    precision = _safe_divide(true_positives, true_positives + false_positives_count)
    recall = _safe_divide(true_positives, true_positives + false_negatives)
    f1 = _safe_f1(precision, recall)
    mean_abs_angle_error = sum(angle_errors) / len(angle_errors) if angle_errors else None
    review_rate = (
        sum(1 for finding in findings if finding.review_required) / len(findings)
        if findings
        else 0.0
    )
    return ClipScore(
        clip_path=clip.resolve_path(manifest_path),
        split=clip.split,
        matches=matches,
        false_positives=false_positives,
        true_positives=true_positives,
        false_positives_count=false_positives_count,
        false_negatives=false_negatives,
        precision=precision,
        recall=recall,
        f1=f1,
        mean_abs_angle_error_deg=mean_abs_angle_error,
        review_rate=review_rate,
    )


def aggregate_scores(split: str, scores: list[ClipScore]) -> AggregateScore:
    true_positives = sum(score.true_positives for score in scores)
    false_positives = sum(score.false_positives_count for score in scores)
    false_negatives = sum(score.false_negatives for score in scores)
    precision = _safe_divide(true_positives, true_positives + false_positives)
    recall = _safe_divide(true_positives, true_positives + false_negatives)
    f1 = _safe_f1(precision, recall)
    angle_errors = [
        match.angle_error_deg
        for score in scores
        for match in score.matches
        if match.angle_error_deg is not None
    ]
    mean_abs_angle_error = sum(angle_errors) / len(angle_errors) if angle_errors else None
    findings_total = sum(
        score.true_positives + score.false_positives_count for score in scores
    )
    review_total = sum(
        sum(1 for finding in score.false_positives if finding.review_required)
        + sum(1 for match in score.matches if match.finding and match.finding.review_required)
        for score in scores
    )
    review_rate = _safe_divide(review_total, findings_total)
    return AggregateScore(
        split=split,
        clip_count=len(scores),
        true_positives=true_positives,
        false_positives=false_positives,
        false_negatives=false_negatives,
        precision=precision,
        recall=recall,
        f1=f1,
        mean_abs_angle_error_deg=mean_abs_angle_error,
        review_rate=review_rate,
    )


def interval_iou(left: IntervalMs, right: IntervalMs) -> float:
    intersection_start = max(left.start, right.start)
    intersection_end = min(left.end, right.end)
    intersection = max(0, intersection_end - intersection_start)
    union = max(left.end, right.end) - min(left.start, right.start)
    return _safe_divide(intersection, union)


def _angle_error(expected: LabeledElement, finding: Finding) -> float | None:
    if expected.reference_split_angle_deg is None:
        return None
    measurement = next(
        (item for item in finding.measurements if item.type == "peak_projected_split_angle"),
        None,
    )
    if measurement is None:
        return None
    return abs(float(expected.reference_split_angle_deg) - measurement.value)


def _safe_divide(numerator: float, denominator: float) -> float:
    if denominator == 0:
        return 0.0
    return numerator / denominator


def _safe_f1(precision: float, recall: float) -> float:
    denominator = precision + recall
    if denominator == 0:
        return 0.0
    return 2 * precision * recall / denominator

