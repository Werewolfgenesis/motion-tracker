from __future__ import annotations

from typing import Annotated

from fastapi import Depends, FastAPI, Header, HTTPException

from motion_analysis.config import Settings, TenantSettings, load_settings
from motion_analysis.errors import CallbackUrlRejected
from motion_analysis.jobs import JobManager
from motion_analysis.pipeline import AnalysisPipeline
from motion_analysis.schemas import AcceptedResponse, AnalysisRequest, AnalysisStatus
from motion_analysis.tenants import tenant_from_authorization
from motion_analysis.video.download import download_video


def create_app(
    settings: Settings | None = None,
    pipeline=None,
    downloader=None,
    callback=None,
) -> FastAPI:
    settings = settings or load_settings()
    if pipeline is None:
        pipeline = AnalysisPipeline(settings)
    jobs = JobManager(
        settings,
        pipeline,
        downloader or download_video,
        callback,
    )
    app = FastAPI(title="Motion analysis", lifespan=jobs.lifespan)
    app.state.jobs = jobs

    def require_tenant(
        authorization: Annotated[str | None, Header()] = None,
    ) -> TenantSettings:
        tenant = tenant_from_authorization(settings.tenants, authorization)
        if tenant is None:
            raise HTTPException(status_code=401, detail="unauthorized")
        return tenant

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/v1/analyses", response_model=AcceptedResponse, status_code=202)
    def create_analysis(
        body: AnalysisRequest,
        tenant: TenantSettings = Depends(require_tenant),
    ) -> AcceptedResponse:
        try:
            accepted = jobs.submit(tenant, body)
        except CallbackUrlRejected as exc:
            raise HTTPException(status_code=400, detail=exc.message) from exc
        if not accepted:
            raise HTTPException(status_code=429, detail="analysis queue is full")
        return AcceptedResponse(analysis_id=body.analysis_id)

    @app.get("/v1/analyses/{analysis_id}", response_model=AnalysisStatus)
    def show_analysis(
        analysis_id: str,
        tenant: TenantSettings = Depends(require_tenant),
    ) -> AnalysisStatus:
        status = jobs.snapshot(tenant.id, analysis_id)
        if status is None:
            raise HTTPException(status_code=404, detail="analysis not found")
        return status

    return app
