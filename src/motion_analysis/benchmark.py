"""Time one local video after the models are loaded and warmed up.

Docker, CPU:
    docker compose run --rm -v "$PWD/clips:/clips:ro" motion-analysis \\
        python -m motion_analysis.benchmark /clips/excerpt.mp4

macOS, Core ML:
    MOTION__RUNTIME__PROVIDER=coreml python -m motion_analysis.benchmark clips/excerpt.mp4

Multiply the printed wall time of a 20-second excerpt by 6 for a guide to a two-minute routine.
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from pathlib import Path

from motion_analysis.config import load_settings
from motion_analysis.pipeline import AnalysisPipeline, PipelineResult


@dataclass(frozen=True)
class BenchmarkReport:
    wall_time_s: float
    decoded_frames: int
    posed_frames: int
    frames_per_second: float


def run_benchmark_steps(load, warmup, analyze, clock) -> BenchmarkReport:
    """Time `analyze` only. `load` and `warmup` run first and are not included."""

    load()
    warmup()
    started = clock()
    result: PipelineResult = analyze()
    elapsed = clock() - started
    frames_per_second = result.decoded_frames / elapsed if elapsed else 0.0
    return BenchmarkReport(
        wall_time_s=elapsed,
        decoded_frames=result.decoded_frames,
        posed_frames=result.posed_frames,
        frames_per_second=frames_per_second,
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Time a local video analysis after model warmup.")
    parser.add_argument("video", type=Path)
    args = parser.parse_args(argv)
    if not args.video.is_file():
        raise SystemExit(f"Video not found: {args.video}")

    settings = load_settings()
    holder: dict[str, AnalysisPipeline] = {}

    def load() -> None:
        holder["pipeline"] = AnalysisPipeline(settings)

    def warmup() -> None:
        holder["pipeline"].warmup()

    def analyze() -> PipelineResult:
        return holder["pipeline"].analyze_path(args.video)

    report = run_benchmark_steps(load, warmup, analyze, time.perf_counter)
    print(f"provider: {settings.runtime.provider}")
    print(f"wall_time_s: {report.wall_time_s:.3f}")
    print(f"decoded_frames: {report.decoded_frames}")
    print(f"posed_frames: {report.posed_frames}")
    print(f"frames_per_second: {report.frames_per_second:.3f}")


if __name__ == "__main__":
    main()
