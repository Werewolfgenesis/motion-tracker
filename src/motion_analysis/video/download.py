from __future__ import annotations

import os
from pathlib import Path

import httpx

from motion_analysis.errors import VideoUnavailable


def download_video(url: str, destination: Path, *, timeout_seconds: float, max_bytes: int) -> None:
    """Stream an http(s) video to a temporary file. The URL itself is never logged."""

    scheme = url.split(":", 1)[0].lower()
    if scheme not in {"http", "https"}:
        raise VideoUnavailable("The video URL must use http or https.")

    destination.parent.mkdir(parents=True, exist_ok=True)
    timeout = httpx.Timeout(timeout_seconds)
    written = 0
    try:
        with httpx.stream("GET", url, timeout=timeout, follow_redirects=True) as response:
            if response.status_code != 200:
                raise VideoUnavailable(f"The video download returned HTTP {response.status_code}.")
            advertised = response.headers.get("content-length")
            if advertised is not None and advertised.isdigit() and int(advertised) > max_bytes:
                raise VideoUnavailable("The video is larger than the configured limit.")
            with destination.open("wb") as handle:
                for chunk in response.iter_bytes():
                    written += len(chunk)
                    if written > max_bytes:
                        raise VideoUnavailable("The video is larger than the configured limit.")
                    handle.write(chunk)
    except VideoUnavailable:
        destination.unlink(missing_ok=True)
        raise
    except httpx.HTTPError as exc:
        destination.unlink(missing_ok=True)
        raise VideoUnavailable("The video could not be downloaded.") from exc

    if written == 0 or not destination.exists() or os.path.getsize(destination) == 0:
        destination.unlink(missing_ok=True)
        raise VideoUnavailable("The downloaded video is empty.")
