from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import av
import cv2
import numpy as np

from motion_analysis.errors import VideoUnreadable


@dataclass
class DecodedFrame:
    index: int
    time_ms: int
    image: np.ndarray


@dataclass
class DecodeStats:
    decoded_frames: int = 0


def iter_frames(path: Path, stride: int, stats: DecodeStats):
    """Yield BGR frames and millisecond timestamps measured from the first frame.

    stride selects which decoded frames are returned. The stats object counts every
    decoded frame, including ones the stride skips.
    """

    if stride < 1:
        raise VideoUnreadable("frame_stride must be at least 1.")
    try:
        container = av.open(str(path))
    except av.AVError as exc:
        raise VideoUnreadable("The video could not be opened.") from exc

    try:
        if not container.streams.video:
            raise VideoUnreadable("The video has no video stream.")
        stream = container.streams.video[0]
        origin: float | None = None
        index = 0
        for frame in container.decode(stream):
            seconds = _seconds(frame, stream)
            if seconds is None:
                continue
            if origin is None:
                origin = seconds
            time_ms = int(round((seconds - origin) * 1000))
            if index % stride == 0:
                rgb = frame.to_ndarray(format="rgb24")
                bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                yield DecodedFrame(index=index, time_ms=time_ms, image=bgr)
            index += 1
        stats.decoded_frames = index
    except VideoUnreadable:
        raise
    except av.AVError as exc:
        raise VideoUnreadable("The video could not be decoded.") from exc
    finally:
        container.close()

    if stats.decoded_frames == 0:
        raise VideoUnreadable("The video contains no decodable frames.")


def _seconds(frame: av.VideoFrame, stream: av.VideoStream) -> float | None:
    if frame.time is not None:
        return float(frame.time)
    if frame.pts is None or stream.time_base is None:
        return None
    return float(frame.pts * stream.time_base)
