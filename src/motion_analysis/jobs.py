from __future__ import annotations

import logging
import queue
import re
import threading
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from motion_analysis.callback import post_callback
from motion_analysis.config import Settings, TenantSettings
from motion_analysis.errors import AnalysisError, CallbackFailed, InferenceFailed
from motion_analysis.schemas import (
    AnalysisRequest,
    AnalysisStatus,
    ErrorBody,
    ErrorCallback,
    SuccessCallback,
)
from motion_analysis.tenants import resolve_callback_url

logger = logging.getLogger(__name__)

Downloader = Callable[..., None]
Callback = Callable[[dict], None]
JobKey = tuple[str, str]
_WAITING = frozenset({"queued", "downloading", "ready"})


@dataclass
class Job:
    request: AnalysisRequest
    tenant_id: str
    callback_url: str
    callback_secret: str
    status: str = "queued"
    error: ErrorBody | None = None
    payload: dict | None = None
    analysis_failed: bool = False


class JobManager:
    """Download workers share one inference thread and the models it already holds."""

    def __init__(
        self,
        settings: Settings,
        pipeline,
        downloader: Downloader,
        callback: Callback | None = None,
    ) -> None:
        self._settings = settings
        self._pipeline = pipeline
        self._downloader = downloader
        self._callback = callback
        self._jobs: dict[JobKey, Job] = {}
        self._downloads: queue.Queue[JobKey] = queue.Queue()
        self._inference: queue.Queue[JobKey] = queue.Queue()
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []

    @asynccontextmanager
    async def lifespan(self, _app):
        self.start()
        try:
            yield
        finally:
            self.stop()

    def start(self) -> None:
        if any(thread.is_alive() for thread in self._threads):
            return
        self._stop.clear()
        self._threads = []
        for index in range(self._settings.runtime.download_concurrency):
            thread = threading.Thread(
                target=self._download_loop,
                name=f"analysis-download-{index}",
                daemon=True,
            )
            self._threads.append(thread)
            thread.start()
        inference = threading.Thread(
            target=self._inference_loop,
            name="analysis-inference",
            daemon=True,
        )
        self._threads.append(inference)
        inference.start()

    def stop(self) -> None:
        self._stop.set()
        for thread in self._threads:
            thread.join(timeout=2)
        self._threads = []

    def submit(self, tenant: TenantSettings, request: AnalysisRequest) -> bool:
        """Accept work. Return False when this client or the process is at its waiting cap.

        A repeated id after a failed callback is delivered again. Any other repeat is accepted
        and left as it is. CallbackUrlRejected propagates for a new job with a rejected URL.
        """

        key = (tenant.id, request.analysis_id)
        with self._lock:
            existing = self._jobs.get(key)
            if existing is not None:
                if existing.status == "callback_failed" and existing.payload is not None:
                    payload = existing.payload
                    failed = existing.analysis_failed
                    job = existing
                else:
                    return True
            else:
                callback_url = resolve_callback_url(
                    tenant,
                    request.callback_url,
                    self._settings.callback.url,
                )
                if self._waiting_count() >= self._settings.runtime.max_queued_jobs:
                    return False
                if self._waiting_count(tenant.id) >= self._settings.runtime.max_queued_jobs_per_tenant:
                    return False
                self._jobs[key] = Job(
                    request=request,
                    tenant_id=tenant.id,
                    callback_url=callback_url,
                    callback_secret=tenant.callback_secret,
                )
                self._downloads.put(key)
                return True
        self._deliver(job, payload, failed)
        return True

    def snapshot(self, tenant_id: str, analysis_id: str) -> AnalysisStatus | None:
        with self._lock:
            job = self._jobs.get((tenant_id, analysis_id))
            if job is None:
                return None
            return AnalysisStatus(
                analysis_id=job.request.analysis_id,
                assessment_id=job.request.assessment_id,
                status=job.status,
                error=job.error,
            )

    def _waiting_count(self, tenant_id: str | None = None) -> int:
        return sum(
            1
            for job in self._jobs.values()
            if job.status in _WAITING and (tenant_id is None or job.tenant_id == tenant_id)
        )

    def _download_loop(self) -> None:
        while not self._stop.is_set():
            try:
                key = self._downloads.get(timeout=0.2)
            except queue.Empty:
                continue
            try:
                self._download(key)
            finally:
                self._downloads.task_done()

    def _inference_loop(self) -> None:
        while not self._stop.is_set():
            try:
                key = self._inference.get(timeout=0.2)
            except queue.Empty:
                continue
            try:
                self._infer(key)
            finally:
                self._inference.task_done()

    def _download(self, key: JobKey) -> None:
        with self._lock:
            job = self._jobs[key]
            if job.status != "queued":
                return
            job.status = "downloading"
            request = job.request
            tenant_id = job.tenant_id
        destination = self._destination(tenant_id, request.analysis_id)
        try:
            self._downloader(
                request.video_url,
                destination,
                timeout_seconds=self._settings.video.download_timeout_seconds,
                max_bytes=self._settings.video.max_bytes,
            )
        except AnalysisError as exc:
            logger.warning("analysis %s failed: %s", request.analysis_id, exc.code)
            self._deliver(job, self._error_payload(request, exc), analysis_failed=True)
            destination.unlink(missing_ok=True)
            return
        except Exception as exc:
            logger.error("analysis %s failed: %s", request.analysis_id, type(exc).__name__)
            self._deliver(
                job,
                self._error_payload(request, InferenceFailed("The analysis failed.")),
                analysis_failed=True,
            )
            destination.unlink(missing_ok=True)
            return
        with self._lock:
            job.status = "ready"
        self._inference.put(key)

    def _infer(self, key: JobKey) -> None:
        with self._lock:
            job = self._jobs[key]
            if job.status != "ready":
                return
            job.status = "running"
            request = job.request
        destination = self._destination(job.tenant_id, request.analysis_id)
        try:
            result = self._pipeline.analyze_path(destination)
            payload = SuccessCallback(
                assessment_id=request.assessment_id,
                analysis_id=request.analysis_id,
                schema_version=self._settings.schema_version,
                model_versions=_model_versions(self._settings),
                findings=result.findings,
            ).model_dump()
            self._deliver(job, payload, analysis_failed=False)
        except AnalysisError as exc:
            logger.warning("analysis %s failed: %s", request.analysis_id, exc.code)
            self._deliver(job, self._error_payload(request, exc), analysis_failed=True)
        except Exception as exc:
            logger.error("analysis %s failed: %s", request.analysis_id, type(exc).__name__)
            self._deliver(
                job,
                self._error_payload(request, InferenceFailed("The analysis failed.")),
                analysis_failed=True,
            )
        finally:
            destination.unlink(missing_ok=True)

    def _deliver(self, job: Job, payload: dict, analysis_failed: bool) -> None:
        error = ErrorBody.model_validate(payload["error"]) if analysis_failed else None
        try:
            if self._callback is not None:
                self._callback(payload)
            else:
                post_callback(
                    self._settings,
                    payload,
                    url=job.callback_url,
                    secret=job.callback_secret,
                )
        except CallbackFailed:
            status = "callback_failed"
        else:
            status = "failed" if analysis_failed else "succeeded"
        with self._lock:
            job.payload = payload
            job.analysis_failed = analysis_failed
            job.error = error
            job.status = status

    def _error_payload(self, request: AnalysisRequest, exc: AnalysisError) -> dict:
        return ErrorCallback(
            assessment_id=request.assessment_id,
            analysis_id=request.analysis_id,
            schema_version=self._settings.schema_version,
            model_versions=_model_versions(self._settings),
            error=ErrorBody(code=exc.code, message=exc.message),
        ).model_dump()

    def _destination(self, tenant_id: str, analysis_id: str) -> Path:
        directory = Path(self._settings.video.temp_dir) / _safe(tenant_id)
        directory.mkdir(parents=True, exist_ok=True)
        return directory / f"{_safe(analysis_id)}.mp4"


def _safe(value: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9._-]", "_", value)
    return safe or "job"


def _model_versions(settings: Settings) -> dict[str, str]:
    return {
        "pose_2d": settings.models.pose.version,
        "detector": settings.models.detector.version,
        "tracker": settings.models.tracker.version,
    }
