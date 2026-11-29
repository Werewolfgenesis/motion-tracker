"""Match a caller to a configured client and choose that job's callback URL."""

from __future__ import annotations

import hashlib
import hmac
from urllib.parse import urlsplit

from motion_analysis.config import TenantSettings
from motion_analysis.errors import CallbackUrlRejected


def tenant_from_authorization(
    tenants: list[TenantSettings],
    authorization: str | None,
) -> TenantSettings | None:
    """Return the client for a bearer key. Missing and unknown keys both return None."""

    if not authorization:
        return None
    scheme, _, token = authorization.partition(" ")
    if scheme.lower() != "bearer":
        return None
    token = token.strip()
    if not token or " " in token:
        return None
    found: TenantSettings | None = None
    for tenant in tenants:
        matched = _keys_match(token, tenant.api_key)
        if matched and found is None:
            found = tenant
    return found


def resolve_callback_url(
    tenant: TenantSettings,
    requested: str | None,
    default_url: str,
) -> str:
    """Use the requested URL, or the configured default, when the host is allowed."""

    chosen = (requested or "").strip() or default_url
    parts = urlsplit(chosen)
    if parts.scheme.lower() not in {"http", "https"}:
        raise CallbackUrlRejected("The callback URL must use http or https.")
    if parts.username is not None or parts.password is not None:
        raise CallbackUrlRejected("The callback URL must not include credentials.")
    host = (parts.hostname or "").lower()
    allowed = {item.lower() for item in tenant.callback_hosts}
    if not host or host not in allowed:
        raise CallbackUrlRejected("The callback host is not allowed.")
    return chosen


def _keys_match(presented: str, stored: str) -> bool:
    return hmac.compare_digest(
        hashlib.sha256(presented.encode()).digest(),
        hashlib.sha256(stored.encode()).digest(),
    )
