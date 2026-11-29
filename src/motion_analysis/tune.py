from __future__ import annotations

import argparse
import random
from dataclasses import dataclass
from pathlib import Path

from motion_analysis.config import ElementsSettings, Settings, SplitLeapSettings, load_settings
from motion_analysis.dataset.manifest import LabeledClip, load_manifest
from motion_analysis.dataset.pose_cache import CachedPoses, PoseCache, build_cache_key
from motion_analysis.dataset.scoring import aggregate_scores, score_clip
from motion_analysis.pipeline import AnalysisPipeline
from motion_analysis.sports.rhythmic_gymnastics.analyze import KNOWN_ELEMENTS, analyze_routine


@dataclass(frozen=True)
class ClipData:
    clip: LabeledClip
    cached: CachedPoses


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Tune split_leap thresholds from labeled clips.")
    parser.add_argument("--manifest", type=Path, default=Path("dataset/labels.yaml"))
    parser.add_argument("--cache-dir", type=Path, default=Path(".cache/poses"))
    parser.add_argument("--trials", type=int, default=200)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args(argv)

    settings = load_settings()
    manifest = load_manifest(args.manifest, KNOWN_ELEMENTS)
    pipeline = AnalysisPipeline(settings)
    cache = PoseCache(args.cache_dir)
    clips = [
        ClipData(
            clip=clip,
            cached=_cached_or_extract(cache, pipeline, clip.resolve_path(args.manifest), settings),
        )
        for clip in manifest.clips
    ]
    tune_clips = [item for item in clips if item.clip.split == "tune"]
    holdout_clips = [item for item in clips if item.clip.split == "holdout"]
    if not tune_clips:
        raise SystemExit("No tune clips found in manifest.")

    rng = random.Random(args.seed)
    base = settings.elements.split_leap
    best = base
    best_metrics = _score_settings(tune_clips, holdout_clips, settings.elements.enabled, best, args.manifest)

    for _ in range(max(0, args.trials)):
        candidate = _sample_candidate(base, rng)
        current = _score_settings(
            tune_clips,
            holdout_clips,
            settings.elements.enabled,
            candidate,
            args.manifest,
        )
        if _is_better(candidate, current, base, best, best_metrics):
            best = candidate
            best_metrics = current

    print("best split_leap settings:")
    print("elements:")
    print("  split_leap:")
    print(f"    min_airborne_ms: {best.min_airborne_ms}")
    print(f"    min_leg_separation_deg: {best.min_leg_separation_deg}")
    print(f"    review_confidence: {best.review_confidence}")
    print(f"    airborne_clearance_ratio: {best.airborne_clearance_ratio}")
    print(f"    min_leg_length_px: {best.min_leg_length_px}")
    print(f"    min_clearance_px: {best.min_clearance_px}")
    print(f"    floor_percentile: {best.floor_percentile}")
    print(f"    max_gap_ms: {best.max_gap_ms}")
    print("")
    _print_split("tune", best_metrics.tune)
    _print_split("holdout", best_metrics.holdout)


@dataclass(frozen=True)
class TrialMetrics:
    tune: tuple[float, float, float, int, int, int]
    holdout: tuple[float, float, float, int, int, int] | None


def _score_settings(
    tune_clips: list[ClipData],
    holdout_clips: list[ClipData],
    enabled: list[str],
    split_leap: SplitLeapSettings,
    manifest_path: Path,
) -> TrialMetrics:
    elements_settings = ElementsSettings(enabled=enabled, split_leap=split_leap)
    tune_scores = []
    for clip_data in tune_clips:
        findings = analyze_routine(clip_data.cached.frames, elements_settings)
        tune_scores.append(score_clip(clip_data.clip, findings, manifest_path))
    tune_agg = aggregate_scores("tune", tune_scores)
    holdout = None
    if holdout_clips:
        holdout_scores = []
        for clip_data in holdout_clips:
            findings = analyze_routine(clip_data.cached.frames, elements_settings)
            holdout_scores.append(score_clip(clip_data.clip, findings, manifest_path))
        holdout_agg = aggregate_scores("holdout", holdout_scores)
        holdout = (
            holdout_agg.f1,
            holdout_agg.review_rate,
            holdout_agg.precision,
            holdout_agg.true_positives,
            holdout_agg.false_positives,
            holdout_agg.false_negatives,
        )
    return TrialMetrics(
        tune=(
            tune_agg.f1,
            tune_agg.review_rate,
            tune_agg.precision,
            tune_agg.true_positives,
            tune_agg.false_positives,
            tune_agg.false_negatives,
        ),
        holdout=holdout,
    )


def _sample_candidate(base: SplitLeapSettings, rng: random.Random) -> SplitLeapSettings:
    return SplitLeapSettings(
        min_airborne_ms=rng.randrange(100, 271, 10),
        min_leg_separation_deg=rng.randrange(70, 156, 5),
        review_confidence=round(rng.uniform(0.2, 0.7), 2),
        airborne_clearance_ratio=round(rng.uniform(0.05, 0.24), 3),
        min_leg_length_px=base.min_leg_length_px,
        min_clearance_px=rng.randrange(4, 25, 2),
        floor_percentile=rng.randrange(70, 99, 2),
        max_gap_ms=rng.randrange(40, 181, 10),
    )


def _is_better(
    candidate: SplitLeapSettings,
    current: TrialMetrics,
    base: SplitLeapSettings,
    best: SplitLeapSettings,
    best_metrics: TrialMetrics,
) -> bool:
    cand_f1, cand_review, _, _, _, _ = current.tune
    best_f1, best_review, _, _, _, _ = best_metrics.tune
    if cand_f1 > best_f1:
        return True
    if cand_f1 < best_f1:
        return False
    if cand_review < best_review:
        return True
    if cand_review > best_review:
        return False
    return _distance(candidate, base) < _distance(best, base)


def _distance(left: SplitLeapSettings, right: SplitLeapSettings) -> float:
    return (
        abs(left.min_airborne_ms - right.min_airborne_ms) / 200
        + abs(left.min_leg_separation_deg - right.min_leg_separation_deg) / 100
        + abs(left.review_confidence - right.review_confidence)
        + abs(left.airborne_clearance_ratio - right.airborne_clearance_ratio) / 0.25
        + abs(left.min_clearance_px - right.min_clearance_px) / 20
        + abs(left.floor_percentile - right.floor_percentile) / 100
        + abs(left.max_gap_ms - right.max_gap_ms) / 200
    )


def _print_split(name: str, metrics: tuple[float, float, float, int, int, int] | None) -> None:
    if metrics is None:
        print(f"{name}: no clips")
        return
    f1, review_rate, precision, tp, fp, fn = metrics
    print(
        f"{name}: tp={tp} fp={fp} fn={fn} "
        f"precision={precision:.3f} f1={f1:.3f} review_rate={review_rate:.3f}"
    )


def _cached_or_extract(
    cache: PoseCache,
    pipeline: AnalysisPipeline,
    clip_path: Path,
    settings: Settings,
) -> CachedPoses:
    key = build_cache_key(clip_path, settings)
    cached = cache.load(key)
    if cached is not None:
        return cached
    frames, decoded_frames, posed_frames = pipeline.extract_poses(clip_path)
    cached = CachedPoses(
        frames=frames,
        decoded_frames=decoded_frames,
        posed_frames=posed_frames,
    )
    cache.save(key, cached)
    return cached


if __name__ == "__main__":
    main()

