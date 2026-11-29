"""Load analysis.yaml and let environment variables override nested keys.

MOTION__RUNTIME__PROVIDER=cpu overrides runtime.provider. The same pattern works
for every other field, so Docker and a native Core ML run can share one file.
"""

from __future__ import annotations

import os
from typing import Literal, Tuple

from pydantic import BaseModel, Field
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    YamlConfigSettingsSource,
)

ProviderName = Literal["cpu", "coreml", "cuda"]


class RuntimeSettings(BaseModel):
    provider: ProviderName = "cpu"
    intra_op_threads: int = 0
    max_queued_jobs: int = Field(default=2, ge=1)
    max_queued_jobs_per_tenant: int = Field(default=1, ge=1)
    download_concurrency: int = Field(default=2, ge=1)


class ServerSettings(BaseModel):
    host: str = "0.0.0.0"
    port: int = 8099


class VideoSettings(BaseModel):
    download_timeout_seconds: float = 120
    max_bytes: int = 1_073_741_824
    frame_stride: int = Field(default=1, ge=1)
    temp_dir: str = "/tmp/motion-analysis"


class DetectorSettings(BaseModel):
    adapter: str = "yolox"
    version: str
    path: str
    url: str | None = None
    sha256: str | None = None
    input_size: Tuple[int, int]
    score_threshold: float = 0.3
    nms_threshold: float = 0.45


class TrackerSettings(BaseModel):
    version: str = "bytetrack"
    track_activation_threshold: float = 0.25
    lost_track_buffer: int = 30
    minimum_matching_threshold: float = 0.8
    frame_rate: int = 30


class PoseSettings(BaseModel):
    adapter: str = "rtmpose_wholebody"
    version: str
    path: str
    url: str | None = None
    sha256: str | None = None
    input_size: Tuple[int, int]
    min_keypoint_confidence: float = 0.3


class ModelsSettings(BaseModel):
    detector: DetectorSettings
    tracker: TrackerSettings
    pose: PoseSettings


class SubjectSettings(BaseModel):
    min_presence_ratio: float = 0.2
    ambiguity_iou: float = 0.3


class SplitLeapSettings(BaseModel):
    min_airborne_ms: int = 150
    min_leg_separation_deg: float = 90
    review_confidence: float = 0.4
    airborne_clearance_ratio: float = 0.12
    min_leg_length_px: float = 20
    min_clearance_px: float = 8
    floor_percentile: float = 90
    max_gap_ms: int = 100


class ElementsSettings(BaseModel):
    enabled: list[str] = Field(default_factory=lambda: ["split_leap"])
    split_leap: SplitLeapSettings = Field(default_factory=SplitLeapSettings)


class CallbackSettings(BaseModel):
    url: str
    token: str = ""
    timeout_seconds: float = 20
    retries: int = Field(default=3, ge=1)


class TenantSettings(BaseModel):
    id: str = Field(min_length=1)
    api_key: str = Field(min_length=1)
    callback_hosts: list[str] = Field(default_factory=list)
    callback_secret: str = ""


def config_path() -> str:
    return os.environ.get("MOTION_CONFIG", "config/analysis.yaml")


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="MOTION__",
        env_nested_delimiter="__",
        extra="ignore",
    )

    schema_version: str = "1"
    runtime: RuntimeSettings = Field(default_factory=RuntimeSettings)
    server: ServerSettings = Field(default_factory=ServerSettings)
    video: VideoSettings = Field(default_factory=VideoSettings)
    models: ModelsSettings
    subject: SubjectSettings = Field(default_factory=SubjectSettings)
    elements: ElementsSettings = Field(default_factory=ElementsSettings)
    callback: CallbackSettings
    tenants: list[TenantSettings] = Field(default_factory=list)

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        yaml_source = YamlConfigSettingsSource(
            settings_cls,
            yaml_file=config_path(),
        )
        return (init_settings, env_settings, yaml_source)


def load_settings() -> Settings:
    """Read the YAML file, then apply MOTION__* environment overrides."""

    return Settings()
