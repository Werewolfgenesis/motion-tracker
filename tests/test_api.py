import threading
import time
from pathlib import Path

from fastapi.testclient import TestClient

from motion_analysis.config import Settings, load_settings
from motion_analysis.errors import CallbackFailed, VideoUnreadable
from motion_analysis.main import create_app
from motion_analysis.pipeline import PipelineResult
from motion_analysis.schemas import (
    Evidence,
    Finding,
    IntervalMs,
    Measurement,
    Phase,
)

_PENDING = {"queued", "downloading", "ready", "running"}


def test_health_and_accepted_analysis_callbacks_findings(tmp_path: Path):
    received: list[dict] = []
    pipeline = FakePipeline(
        PipelineResult(findings=[_finding()], decoded_frames=3, posed_frames=2)
    )
    settings = _settings(tmp_path)
    app = create_app(
        settings,
        pipeline=pipeline,
        downloader=_write_placeholder,
        callback=received.append,
    )

    with TestClient(app) as client:
        assert client.get("/health").json() == {"status": "ok"}
        response = client.post(
            "/v1/analyses",
            json=_request("analysis-1"),
            headers=_headers(settings, "local"),
        )
        assert response.status_code == 202
        assert response.json() == {"analysis_id": "analysis-1", "status": "accepted"}
        body = _wait(client, "analysis-1", headers=_headers(settings, "local"))

    assert body["status"] == "succeeded"
    assert received[0]["findings"][0]["element_type"] == "split_leap"
    assert pipeline.calls == 1


def test_unreadable_video_callbacks_an_error_without_findings(tmp_path: Path):
    received: list[dict] = []
    pipeline = FakePipeline(error=VideoUnreadable("The video could not be opened."))
    settings = _settings(tmp_path)
    app = create_app(
        settings,
        pipeline=pipeline,
        downloader=_write_placeholder,
        callback=received.append,
    )

    with TestClient(app) as client:
        response = client.post(
            "/v1/analyses",
            json=_request("analysis-bad"),
            headers=_headers(settings, "local"),
        )
        assert response.status_code == 202
        body = _wait(client, "analysis-bad", headers=_headers(settings, "local"))

    assert body["status"] == "failed"
    assert body["error"]["code"] == "video_unreadable"
    assert "findings" not in received[0]
    assert received[0]["error"]["code"] == "video_unreadable"


def test_duplicate_analysis_is_not_started_twice(tmp_path: Path):
    pipeline = FakePipeline(PipelineResult(findings=[], decoded_frames=1, posed_frames=0))
    settings = _settings(tmp_path)
    app = create_app(
        settings,
        pipeline=pipeline,
        downloader=_write_placeholder,
        callback=lambda _payload: None,
    )

    with TestClient(app) as client:
        headers = _headers(settings, "local")
        assert client.post("/v1/analyses", json=_request("analysis-once"), headers=headers).status_code == 202
        _wait(client, "analysis-once", headers=headers)
        again = client.post("/v1/analyses", json=_request("analysis-once"), headers=headers)
        assert again.status_code == 202

    assert pipeline.calls == 1


def test_failed_callback_is_resent_without_another_analysis(tmp_path: Path):
    callback = FlakyCallback()
    pipeline = FakePipeline(PipelineResult(findings=[], decoded_frames=1, posed_frames=0))
    settings = _settings(tmp_path)
    app = create_app(
        settings,
        pipeline=pipeline,
        downloader=_write_placeholder,
        callback=callback,
    )

    with TestClient(app) as client:
        headers = _headers(settings, "local")
        client.post("/v1/analyses", json=_request("analysis-retry"), headers=headers)
        first = _wait(client, "analysis-retry", headers=headers)
        assert first["status"] == "callback_failed"
        client.post("/v1/analyses", json=_request("analysis-retry"), headers=headers)
        second = _wait(client, "analysis-retry", "succeeded", headers=headers)

    assert second["status"] == "succeeded"
    assert pipeline.calls == 1
    assert callback.calls == 2
    assert callback.payloads[0]["findings"] == []


def test_full_queue_returns_429(tmp_path: Path):
    pipeline = BlockingPipeline()
    settings = _settings(tmp_path)
    settings = settings.model_copy(
        update={"runtime": settings.runtime.model_copy(update={"max_queued_jobs": 1})}
    )
    app = create_app(
        settings,
        pipeline=pipeline,
        downloader=_write_placeholder,
        callback=lambda _payload: None,
    )

    with TestClient(app) as client:
        headers = _headers(settings, "local")
        assert client.post("/v1/analyses", json=_request("running"), headers=headers).status_code == 202
        assert pipeline.started.wait(timeout=2)
        assert client.post("/v1/analyses", json=_request("queued"), headers=headers).status_code == 202
        rejected = client.post("/v1/analyses", json=_request("overflow"), headers=headers)
        assert rejected.status_code == 429
        pipeline.release.set()
        _wait(client, "running", headers=headers)
        _wait(client, "queued", headers=headers)


def test_missing_or_unknown_key_is_unauthorized(tmp_path: Path):
    pipeline = FakePipeline(PipelineResult(findings=[], decoded_frames=1, posed_frames=0))
    app = create_app(
        _settings(tmp_path),
        pipeline=pipeline,
        downloader=_write_placeholder,
        callback=lambda _payload: None,
    )

    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        missing = client.post("/v1/analyses", json=_request("analysis-open"))
        assert missing.status_code == 401
        unknown = client.post(
            "/v1/analyses",
            json=_request("analysis-open"),
            headers={"Authorization": "Bearer not-a-client"},
        )
        assert unknown.status_code == 401
        assert client.get("/v1/analyses/analysis-open").status_code == 401

    assert pipeline.calls == 0


def test_disallowed_callback_host_is_rejected(tmp_path: Path):
    pipeline = FakePipeline(PipelineResult(findings=[], decoded_frames=1, posed_frames=0))
    settings = _settings(tmp_path)
    app = create_app(
        settings,
        pipeline=pipeline,
        downloader=_write_placeholder,
        callback=lambda _payload: None,
    )
    body = _request("analysis-evil")
    body["callback_url"] = "http://evil.example/hook"

    with TestClient(app) as client:
        rejected = client.post(
            "/v1/analyses",
            json=body,
            headers=_headers(settings, "local"),
        )
        assert rejected.status_code == 400
        omitted = client.post(
            "/v1/analyses",
            json=_request("analysis-helti"),
            headers=_headers(settings, "helti"),
        )
        assert omitted.status_code == 400

    assert pipeline.calls == 0


def test_same_analysis_id_belongs_to_each_client(tmp_path: Path):
    pipeline = FakePipeline(PipelineResult(findings=[], decoded_frames=1, posed_frames=0))
    settings = _settings(tmp_path)
    app = create_app(
        settings,
        pipeline=pipeline,
        downloader=_write_placeholder,
        callback=lambda _payload: None,
    )
    local_body = _request("analysis-shared")
    local_body["assessment_id"] = "local-assessment"
    helti_body = _request("analysis-shared")
    helti_body["assessment_id"] = "helti-assessment"
    helti_body["callback_url"] = "http://helti-be/callback"

    with TestClient(app) as client:
        local_headers = _headers(settings, "local")
        helti_headers = _headers(settings, "helti")
        assert client.post("/v1/analyses", json=local_body, headers=local_headers).status_code == 202
        assert client.post("/v1/analyses", json=helti_body, headers=helti_headers).status_code == 202
        local_status = _wait(client, "analysis-shared", headers=local_headers)
        helti_status = _wait(client, "analysis-shared", headers=helti_headers)
        assert client.post(
            "/v1/analyses",
            json=_request("analysis-local-only"),
            headers=local_headers,
        ).status_code == 202
        _wait(client, "analysis-local-only", headers=local_headers)
        hidden = client.get("/v1/analyses/analysis-local-only", headers=helti_headers)

    assert local_status["assessment_id"] == "local-assessment"
    assert helti_status["assessment_id"] == "helti-assessment"
    assert hidden.status_code == 404
    assert pipeline.calls == 3


def test_per_tenant_queue_limit_leaves_room_for_another_client(tmp_path: Path):
    pipeline = BlockingPipeline()
    settings = _settings(tmp_path)
    settings = settings.model_copy(
        update={
            "runtime": settings.runtime.model_copy(
                update={"max_queued_jobs": 4, "max_queued_jobs_per_tenant": 1}
            )
        }
    )
    app = create_app(
        settings,
        pipeline=pipeline,
        downloader=_write_placeholder,
        callback=lambda _payload: None,
    )
    helti_body = _request("helti-waiting")
    helti_body["callback_url"] = "http://helti-be/callback"

    with TestClient(app) as client:
        local_headers = _headers(settings, "local")
        assert client.post("/v1/analyses", json=_request("running"), headers=local_headers).status_code == 202
        assert pipeline.started.wait(timeout=2)
        assert client.post("/v1/analyses", json=_request("queued"), headers=local_headers).status_code == 202
        rejected = client.post("/v1/analyses", json=_request("overflow"), headers=local_headers)
        assert rejected.status_code == 429
        accepted = client.post(
            "/v1/analyses",
            json=helti_body,
            headers=_headers(settings, "helti"),
        )
        assert accepted.status_code == 202
        pipeline.release.set()
        _wait(client, "running", headers=local_headers)
        _wait(client, "queued", headers=local_headers)
        _wait(client, "helti-waiting", headers=_headers(settings, "helti"))


def test_next_download_starts_while_inference_is_blocked(tmp_path: Path):
    pipeline = BlockingPipeline()
    downloaded = threading.Event()

    def downloader(url: str, destination: Path, *, timeout_seconds: float, max_bytes: int) -> None:
        del url, timeout_seconds, max_bytes
        destination.write_bytes(b"placeholder")
        if destination.name.startswith("analysis-next"):
            downloaded.set()

    settings = _settings(tmp_path)
    app = create_app(
        settings,
        pipeline=pipeline,
        downloader=downloader,
        callback=lambda _payload: None,
    )

    with TestClient(app) as client:
        headers = _headers(settings, "local")
        assert client.post("/v1/analyses", json=_request("analysis-hold"), headers=headers).status_code == 202
        assert pipeline.started.wait(timeout=2)
        assert client.post("/v1/analyses", json=_request("analysis-next"), headers=headers).status_code == 202
        assert downloaded.wait(timeout=2)
        pipeline.release.set()
        _wait(client, "analysis-hold", headers=headers)
        _wait(client, "analysis-next", headers=headers)


class FakePipeline:
    def __init__(self, result: PipelineResult | None = None, error: Exception | None = None) -> None:
        self.result = result
        self.error = error
        self.calls = 0

    def analyze_path(self, _path: Path) -> PipelineResult:
        self.calls += 1
        if self.error is not None:
            raise self.error
        assert self.result is not None
        return self.result


class BlockingPipeline:
    def __init__(self) -> None:
        self.started = threading.Event()
        self.release = threading.Event()

    def analyze_path(self, _path: Path) -> PipelineResult:
        self.started.set()
        self.release.wait(timeout=5)
        return PipelineResult(findings=[], decoded_frames=1, posed_frames=0)


class FlakyCallback:
    def __init__(self) -> None:
        self.calls = 0
        self.payloads: list[dict] = []

    def __call__(self, payload: dict) -> None:
        self.calls += 1
        self.payloads.append(payload)
        if self.calls == 1:
            raise CallbackFailed("callback failed")


def _settings(tmp_path: Path) -> Settings:
    settings = load_settings()
    return settings.model_copy(
        update={"video": settings.video.model_copy(update={"temp_dir": str(tmp_path)})}
    )


def _headers(settings: Settings, tenant_id: str) -> dict[str, str]:
    tenant = next(item for item in settings.tenants if item.id == tenant_id)
    return {"Authorization": f"Bearer {tenant.api_key}"}


def _request(analysis_id: str) -> dict[str, str]:
    return {
        "assessment_id": "assessment-123",
        "analysis_id": analysis_id,
        "video_url": "https://storage.example/routine.mp4",
        "analysis_type": "rhythmic_gymnastics",
    }


def _write_placeholder(url: str, destination: Path, *, timeout_seconds: float, max_bytes: int) -> None:
    del url, timeout_seconds, max_bytes
    destination.write_bytes(b"placeholder")


def _wait(
    client: TestClient,
    analysis_id: str,
    wanted: str | None = None,
    headers: dict[str, str] | None = None,
) -> dict:
    deadline = time.time() + 2
    last: dict = {}
    while time.time() < deadline:
        last = client.get(f"/v1/analyses/{analysis_id}", headers=headers).json()
        if last["status"] not in _PENDING and (wanted is None or last["status"] == wanted):
            return last
        time.sleep(0.01)
    raise AssertionError(f"timed out waiting for {analysis_id}: {last}")


def _finding() -> Finding:
    interval = IntervalMs(start=300, end=500)
    return Finding(
        element_type="split_leap",
        interval_ms=interval,
        phase=Phase(type="airborne", interval_ms=interval),
        measurements=[
            Measurement(type="peak_projected_split_angle", value=154, unit="deg", time_ms=400)
        ],
        evidence=Evidence(frame_time_ms=400, clip_interval_ms=interval),
        review_required=False,
    )
