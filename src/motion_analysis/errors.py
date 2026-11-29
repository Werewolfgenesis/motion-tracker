from __future__ import annotations


class AnalysisError(Exception):
    """A task failure reported to Spring as an error callback, not an empty finding list."""

    code = "inference_failed"

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class VideoUnavailable(AnalysisError):
    code = "video_unavailable"


class VideoUnreadable(AnalysisError):
    code = "video_unreadable"


class InferenceFailed(AnalysisError):
    code = "inference_failed"


class CallbackFailed(Exception):
    """The analysis finished, but the client did not accept the callback."""


class CallbackUrlRejected(Exception):
    """The callback URL is not one this client may use."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message
