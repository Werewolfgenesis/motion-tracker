from __future__ import annotations

import argparse
from pathlib import Path

from motion_analysis.config import Settings, load_settings
from motion_analysis.dataset.manifest import load_manifest
from motion_analysis.dataset.pose_cache import CachedPoses, PoseCache, build_cache_key
from motion_analysis.dataset.scoring import aggregate_scores, score_clip
from motion_analysis.pipeline import AnalysisPipeline
from motion_analysis.sports.rhythmic_gymnastics.analyze import KNOWN_ELEMENTS, analyze_routine


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate labeled clips against element rules.")
    parser.add_argument("--manifest", type=Path, default=Path("dataset/labels.yaml"))
    parser.add_argument("--cache-dir", type=Path, default=Path(".cache/poses"))
    parser.add_argument("--clip", type=str, default=None, help="Optional clip path from labels.yaml")
    args = parser.parse_args(argv)

    settings = load_settings()
    manifest = load_manifest(args.manifest, KNOWN_ELEMENTS)
    cache = PoseCache(args.cache_dir)
    pipeline = AnalysisPipeline(settings)

    selected = manifest.clips
    if args.clip:
        selected = [clip for clip in manifest.clips if clip.path == args.clip]
        if not selected:
            raise SystemExit(f"Clip not found in manifest: {args.clip}")

    scores = []
    for clip in selected:
        clip_path = clip.resolve_path(args.manifest)
        cached = _cached_or_extract(cache, pipeline, clip_path, settings)
        findings = analyze_routine(cached.frames, settings.elements)
        score = score_clip(clip, findings, args.manifest)
        scores.append(score)
        print(
            f"\nclip={clip.path} split={clip.split} "
            f"tp={score.true_positives} fp={score.false_positives_count} fn={score.false_negatives} "
            f"f1={score.f1:.3f} review_rate={score.review_rate:.3f}"
        )
        for match in score.matches:
            expected_text = (
                f"{match.expected.type}:{match.expected.start_ms}-{match.expected.end_ms}"
                if match.expected.start_ms is not None and match.expected.end_ms is not None
                else f"{match.expected.type}:interval=none"
            )
            found_text = "none"
            if match.finding is not None:
                found_text = (
                    f"{match.finding.element_type}:"
                    f"{match.finding.interval_ms.start}-{match.finding.interval_ms.end}"
                )
            iou_text = "-" if match.iou is None else f"{match.iou:.2f}"
            angle_error = "-" if match.angle_error_deg is None else f"{match.angle_error_deg:.2f}"
            review = "no"
            if match.finding is not None and match.finding.review_required:
                review = "yes"
            print(
                f"  expected={expected_text} found={found_text} "
                f"iou={iou_text} angle_err={angle_error} review={review}"
            )
        for finding in score.false_positives:
            print(
                f"  false_positive={finding.element_type}:"
                f"{finding.interval_ms.start}-{finding.interval_ms.end} "
                f"review={'yes' if finding.review_required else 'no'}"
            )

    if not scores:
        print("No clips selected.")
        return

    print("\n=== aggregate ===")
    for split in ("tune", "holdout"):
        split_scores = [score for score in scores if score.split == split]
        if not split_scores:
            continue
        agg = aggregate_scores(split, split_scores)
        angle = "-" if agg.mean_abs_angle_error_deg is None else f"{agg.mean_abs_angle_error_deg:.2f}"
        print(
            f"{split}: clips={agg.clip_count} tp={agg.true_positives} fp={agg.false_positives} "
            f"fn={agg.false_negatives} precision={agg.precision:.3f} recall={agg.recall:.3f} "
            f"f1={agg.f1:.3f} angle_mae={angle} review_rate={agg.review_rate:.3f}"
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

