"""Download the ONNX weights named in config/analysis.yaml and check their sha256."""

from __future__ import annotations

import hashlib
import os
import sys
import urllib.request
from pathlib import Path

import yaml

CHUNK = 1024 * 1024


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(CHUNK)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def download(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".partial")
    request = urllib.request.Request(url, headers={"User-Agent": "motion-analysis"})
    try:
        with urllib.request.urlopen(request, timeout=120) as response, temporary.open("wb") as handle:
            while True:
                block = response.read(CHUNK)
                if not block:
                    break
                handle.write(block)
        temporary.replace(destination)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def main() -> None:
    config_file = Path(os.environ.get("MOTION_CONFIG", "config/analysis.yaml"))
    document = yaml.safe_load(config_file.read_text())
    models = document["models"]
    for name in ("detector", "pose"):
        entry = models[name]
        destination = Path(entry["path"])
        expected = str(entry["sha256"])
        if destination.exists() and sha256(destination) == expected:
            print(f"{name}: {destination} already matches")
            continue
        print(f"{name}: downloading {destination.name}")
        download(entry["url"], destination)
        actual = sha256(destination)
        if actual != expected:
            destination.unlink(missing_ok=True)
            raise SystemExit(f"{name}: checksum mismatch, expected {expected}, got {actual}")
        print(f"{name}: saved {destination}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # noqa: BLE001 — surface a single download error to the shell
        print(f"download failed: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
