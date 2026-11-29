from motion_analysis.schemas import (
    ErrorBody,
    ErrorCallback,
    Evidence,
    Finding,
    IntervalMs,
    Measurement,
    Phase,
    SuccessCallback,
)


def _finding() -> Finding:
    interval = IntervalMs(start=12100, end=12700)
    return Finding(
        element_type="split_leap",
        interval_ms=interval,
        phase=Phase(type="airborne", interval_ms=IntervalMs(start=12300, end=12600)),
        measurements=[
            Measurement(
                type="peak_projected_split_angle",
                value=154,
                unit="deg",
                time_ms=12400,
            )
        ],
        evidence=Evidence(frame_time_ms=12400, clip_interval_ms=interval),
        review_required=False,
    )


def test_success_callback_matches_the_spring_contract():
    payload = SuccessCallback(
        assessment_id="assessment-123",
        analysis_id="analysis-123",
        schema_version="1",
        model_versions={"pose_2d": "dw-ll_ucoco_384", "detector": "yolox_l", "tracker": "bytetrack"},
        findings=[_finding()],
    ).model_dump()

    assert payload["findings"][0]["element_type"] == "split_leap"
    assert payload["findings"][0]["measurements"][0]["unit"] == "deg"
    assert payload["model_versions"]["pose_2d"] == "dw-ll_ucoco_384"


def test_error_callback_has_no_findings_list():
    payload = ErrorCallback(
        assessment_id="assessment-123",
        analysis_id="analysis-123",
        schema_version="1",
        model_versions={"pose_2d": "dw-ll_ucoco_384"},
        error=ErrorBody(code="video_unreadable", message="The video could not be opened."),
    ).model_dump()

    assert "findings" not in payload
    assert payload["error"]["code"] == "video_unreadable"
