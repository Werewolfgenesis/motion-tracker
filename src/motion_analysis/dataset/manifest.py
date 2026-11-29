from __future__ import annotations

from pathlib import Path
from typing import Iterable, Literal

import yaml
from pydantic import BaseModel, Field, ValidationError, model_validator


class LabeledElement(BaseModel):
    type: str
    start_ms: int | None = None
    end_ms: int | None = None
    reference_split_angle_deg: float | None = None

    @model_validator(mode="after")
    def validate_interval(self) -> "LabeledElement":
        has_start = self.start_ms is not None
        has_end = self.end_ms is not None
        if has_start != has_end:
            raise ValueError("start_ms and end_ms must both be set or both be omitted")
        if has_start and has_end and self.start_ms >= self.end_ms:
            raise ValueError("start_ms must be lower than end_ms")
        return self


class LabeledClip(BaseModel):
    path: str = Field(min_length=1)
    split: Literal["tune", "holdout"] = "tune"
    elements: list[LabeledElement] = Field(default_factory=list)

    def resolve_path(self, manifest_path: Path) -> Path:
        return (manifest_path.parent / self.path).resolve()


class DatasetManifest(BaseModel):
    clips: list[LabeledClip] = Field(default_factory=list)


def load_manifest(path: Path, known_elements: Iterable[str]) -> DatasetManifest:
    known = set(known_elements)
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    try:
        manifest = DatasetManifest.model_validate(payload)
    except ValidationError as exc:
        raise ValueError(f"Invalid manifest: {path}") from exc

    for clip in manifest.clips:
        clip_path = clip.resolve_path(path)
        if not clip_path.is_file():
            raise ValueError(f"Clip file does not exist: {clip.path}")
        for element in clip.elements:
            if element.type not in known:
                known_text = ", ".join(sorted(known)) if known else "<none>"
                raise ValueError(
                    f"Unsupported element type '{element.type}' in {clip.path}. "
                    f"Known elements: {known_text}"
                )
    return manifest

