import hashlib
import hmac

import httpx
import pytest

from motion_analysis.callback import encode_payload, post_callback, signature_header
from motion_analysis.config import TenantSettings, load_settings
from motion_analysis.errors import CallbackUrlRejected
from motion_analysis.tenants import resolve_callback_url


def test_signature_header_is_hmac_sha256():
    body = b'{"ok":true}'
    expected = hmac.new(b"secret", body, hashlib.sha256).hexdigest()
    assert signature_header("secret", body) == f"sha256={expected}"


def test_post_callback_signs_the_body_sent_to_the_job_url(monkeypatch):
    captured: dict = {}

    class Response:
        def raise_for_status(self) -> None:
            return None

    def fake_post(url: str, *, content: bytes, headers: dict, timeout: float) -> Response:
        captured["url"] = url
        captured["content"] = content
        captured["headers"] = headers
        captured["timeout"] = timeout
        return Response()

    monkeypatch.setattr(httpx, "post", fake_post)
    settings = load_settings()
    settings = settings.model_copy(
        update={"callback": settings.callback.model_copy(update={"token": "sink-token"})}
    )
    post_callback(settings, {"n": 1}, url="http://helti-be/callback", secret="sekret")

    assert captured["url"] == "http://helti-be/callback"
    assert captured["content"] == encode_payload({"n": 1})
    assert captured["headers"]["X-Motion-Signature"] == signature_header("sekret", captured["content"])
    assert captured["headers"]["Authorization"] == "Bearer sink-token"


def test_post_callback_omits_the_signature_when_the_secret_is_empty(monkeypatch):
    captured: dict = {}

    class Response:
        def raise_for_status(self) -> None:
            return None

    def fake_post(url: str, *, content: bytes, headers: dict, timeout: float) -> Response:
        del url, content, timeout
        captured["headers"] = headers
        return Response()

    monkeypatch.setattr(httpx, "post", fake_post)
    post_callback(load_settings(), {"n": 1}, url="http://callback-sink:8090/callback", secret="")
    assert "X-Motion-Signature" not in captured["headers"]


def test_configured_clients_accept_only_their_callback_hosts():
    settings = load_settings()
    local = next(item for item in settings.tenants if item.id == "local")
    helti = next(item for item in settings.tenants if item.id == "helti")

    assert resolve_callback_url(local, None, settings.callback.url) == settings.callback.url
    with pytest.raises(CallbackUrlRejected):
        resolve_callback_url(helti, None, settings.callback.url)
    assert (
        resolve_callback_url(helti, "https://helti-be/hooks/motion", settings.callback.url)
        == "https://helti-be/hooks/motion"
    )


def test_callback_url_rejects_credentials_other_schemes_and_unknown_hosts():
    tenant = TenantSettings(id="local", api_key="local-dev", callback_hosts=["localhost"])

    with pytest.raises(CallbackUrlRejected, match="credentials"):
        resolve_callback_url(tenant, "http://user:pass@localhost/callback", "http://localhost/callback")
    with pytest.raises(CallbackUrlRejected, match="http or https"):
        resolve_callback_url(tenant, "ftp://localhost/callback", "http://localhost/callback")
    with pytest.raises(CallbackUrlRejected, match="not allowed"):
        resolve_callback_url(tenant, "http://evil.example/callback", "http://localhost/callback")
