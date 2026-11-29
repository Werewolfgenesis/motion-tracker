from pathlib import Path

import av
import numpy as np

from motion_analysis.video.frames import DecodeStats, iter_frames


def test_timestamps_are_measured_from_the_first_frame(tmp_path: Path):
    video = tmp_path / "clip.mp4"
    _write_video(video, frames=5, fps=10, size=(64, 48))
    stats = DecodeStats()

    decoded = list(iter_frames(video, stride=1, stats=stats))

    assert stats.decoded_frames == 5
    assert [frame.time_ms for frame in decoded] == [0, 100, 200, 300, 400]
    assert decoded[0].image.shape == (48, 64, 3)


def _write_video(path: Path, frames: int, fps: int, size: tuple[int, int]) -> None:
    width, height = size
    container = av.open(str(path), mode="w")
    stream = container.add_stream("mpeg4", rate=fps)
    stream.width = width
    stream.height = height
    stream.pix_fmt = "yuv420p"
    for index in range(frames):
        array = np.zeros((height, width, 3), dtype=np.uint8)
        array[..., 0] = index * 20
        frame = av.VideoFrame.from_ndarray(array, format="rgb24")
        frame.pts = index
        for packet in stream.encode(frame):
            container.mux(packet)
    for packet in stream.encode():
        container.mux(packet)
    container.close()
