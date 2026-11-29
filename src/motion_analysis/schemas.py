from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class IntervalMs(BaseModel):
    start: int
    end: int


class Phase(BaseModel):
    type: str
    interval_ms: IntervalMs


class Measurement(BaseModel):
    type: str
    value: float
    unit: str
    time_ms: int


class Evidence(BaseModel):
    frame_time_ms: int
    clip_interval_ms: IntervalMs


class Finding(BaseModel):
    element_type: str
    interval_ms: IntervalMs
    phase: Phase
    measurements: list[Measurement]
    evidence: Evidence
    review_required: bool


class ErrorBody(BaseModel):
    code: Literal["video_unavailable", "video_unreadable", "inference_failed"]
    message: str


class SuccessCallback(BaseModel):
    assessment_id: str
    analysis_id: str
    schema_version: str
    model_versions: dict[str, str]
    findings: list[Finding]


class ErrorCallback(BaseModel):
    assessment_id: str
    analysis_id: str
    schema_version: str
    model_versions: dict[str, str]
    error: ErrorBody


class AnalysisRequest(BaseModel):
    assessment_id: str = Field(min_length=1)
    analysis_id: str = Field(min_length=1)
    video_url: str = Field(min_length=1)
    analysis_type: Literal["rhythmic_gymnastics"]
    callback_url: str | None = None


class AcceptedResponse(BaseModel):
    analysis_id: str
    status: Literal["accepted"] = "accepted"


class AnalysisStatus(BaseModel):
    analysis_id: str
    assessment_id: str
    status: str
    error: ErrorBody | None = None
