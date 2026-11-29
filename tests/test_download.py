import pytest

from motion_analysis.errors import VideoUnavailable
from motion_analysis.video.download import download_video


def test_download_rejects_non_http_urls(tmp_path):
    with pytest.raises(VideoUnavailable, match="http or https"):
        download_video(
            "file:///tmp/routine.mp4",
            tmp_path / "routine.mp4",
            timeout_seconds=1,
            max_bytes=100,
        )
