from motion_analysis.benchmark import run_benchmark_steps
from motion_analysis.pipeline import PipelineResult


def test_benchmark_timer_excludes_load_and_warmup():
    class Clock:
        def __init__(self) -> None:
            self.now = 0.0

        def __call__(self) -> float:
            return self.now

    clock = Clock()

    def load() -> None:
        clock.now += 100

    def warmup() -> None:
        clock.now += 50

    def analyze() -> PipelineResult:
        clock.now += 10
        return PipelineResult(findings=[], decoded_frames=30, posed_frames=28)

    report = run_benchmark_steps(load, warmup, analyze, clock)

    assert report.wall_time_s == 10
    assert report.decoded_frames == 30
    assert report.posed_frames == 28
    assert report.frames_per_second == 3
