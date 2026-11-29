from __future__ import annotations

from pathlib import Path

import pytest

from motion_analysis.dataset.manifest import load_manifest


def test_manifest_loads_and_resolves_relative_clip_paths(tmp_path: Path) -> None:
    clips = tmp_path / "clips"
    clips.mkdir()
    (clips / "sample.mp4").write_bytes(b"video")
    manifest_path = tmp_path / "labels.yaml"
    manifest_path.write_text(
        "clips:\n"
        "  - path: clips/sample.mp4\n"
        "    split: tune\n"
        "    elements:\n"
        "      - type: split_leap\n"
        "        start_ms: 100\n"
        "        end_ms: 300\n",
        encoding="utf-8",
    )

    manifest = load_manifest(manifest_path, {"split_leap"})
    assert len(manifest.clips) == 1
    assert manifest.clips[0].resolve_path(manifest_path) == (clips / "sample.mp4").resolve()


def test_manifest_rejects_unknown_element(tmp_path: Path) -> None:
    clips = tmp_path / "clips"
    clips.mkdir()
    (clips / "sample.mp4").write_bytes(b"video")
    manifest_path = tmp_path / "labels.yaml"
    manifest_path.write_text(
        "clips:\n"
        "  - path: clips/sample.mp4\n"
        "    split: tune\n"
        "    elements:\n"
        "      - type: unknown\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Unsupported element type"):
        load_manifest(manifest_path, {"split_leap"})


def test_manifest_rejects_reversed_interval(tmp_path: Path) -> None:
    clips = tmp_path / "clips"
    clips.mkdir()
    (clips / "sample.mp4").write_bytes(b"video")
    manifest_path = tmp_path / "labels.yaml"
    manifest_path.write_text(
        "clips:\n"
        "  - path: clips/sample.mp4\n"
        "    split: tune\n"
        "    elements:\n"
        "      - type: split_leap\n"
        "        start_ms: 300\n"
        "        end_ms: 100\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Invalid manifest"):
        load_manifest(manifest_path, {"split_leap"})


def test_manifest_rejects_missing_clip_file(tmp_path: Path) -> None:
    manifest_path = tmp_path / "labels.yaml"
    manifest_path.write_text(
        "clips:\n"
        "  - path: clips/missing.mp4\n"
        "    split: tune\n"
        "    elements: []\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Clip file does not exist"):
        load_manifest(manifest_path, {"split_leap"})

