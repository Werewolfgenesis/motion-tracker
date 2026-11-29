from __future__ import annotations

import hashlib
import hmac
import json

import httpx

from motion_analysis.config import Settings
from motion_analysis.errors import CallbackFailed


def encode_payload(payload: dict) -> bytes:
    return json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def signature_header(secret: str, body: bytes) -> str:
    digest = hmac.new(secret.encode("utf-8"), body, hashlib.sha256).hexdigest()
    return f"sha256={digest}"


def post_callback(settings: Settings, payload: dict, *, url: str, secret: str) -> None:
    body = encode_payload(payload)
    headers = {"content-type": "application/json"}
    if settings.callback.token:
        headers["Authorization"] = f"Bearer {settings.callback.token}"
    if secret:
        headers["X-Motion-Signature"] = signature_header(secret, body)
    last_error: Exception | None = None
    for _ in range(settings.callback.retries):
        try:
            response = httpx.post(
                url,
                content=body,
                headers=headers,
                timeout=settings.callback.timeout_seconds,
            )
            response.raise_for_status()
            return
        except httpx.HTTPError as exc:
            last_error = exc
    raise CallbackFailed("The callback was not accepted.") from last_error
