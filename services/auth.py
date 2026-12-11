"""
services/auth.py — Server-side authentication, principals, and authorization checks.
"""

from __future__ import annotations

import hmac
import json
import logging
from dataclasses import dataclass
from typing import Any

from fastapi import Depends, Header, HTTPException

import config

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Principal:
    """Authenticated caller identity and server-verified permissions."""

    user_id: str
    roles: frozenset[str]

    @property
    def is_admin(self) -> bool:
        return "admin" in self.roles

    @property
    def can_upload(self) -> bool:
        return self.is_admin or "uploader" in self.roles


def _load_configured_tokens() -> list[tuple[str, Principal]]:
    """Build (secret_token, Principal) pairs from environment configuration."""
    entries: list[tuple[str, Principal]] = []
    if config.CLIPMATCH_API_KEY:
        entries.append(
            (
                config.CLIPMATCH_API_KEY,
                Principal(
                    user_id="admin",
                    roles=frozenset({"admin", "uploader", "reader"}),
                ),
            )
        )

    raw_users = config.CLIPMATCH_USER_TOKENS
    if raw_users:
        try:
            parsed = json.loads(raw_users)
            if isinstance(parsed, dict):
                for token, info in parsed.items():
                    if not isinstance(token, str) or not token.strip() or not isinstance(info, dict):
                        continue
                    user_id = str(info.get("user_id") or "").strip()
                    if not user_id:
                        continue
                    raw_roles = info.get("roles") or ["uploader", "reader"]
                    roles = frozenset(str(r).strip().lower() for r in raw_roles if str(r).strip())
                    entries.append((token.strip(), Principal(user_id=user_id, roles=roles)))
        except json.JSONDecodeError as exc:
            logger.error("Invalid CLIPMATCH_USER_TOKENS JSON configuration: %s", exc)
    return entries


def _extract_token(x_api_key: str | None, authorization: str | None) -> str:
    provided = (x_api_key or "").strip()
    if not provided and authorization:
        scheme, _, token = authorization.partition(" ")
        if scheme.lower() == "bearer":
            provided = token.strip()
    return provided


def authenticate_request(
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    authorization: str | None = Header(default=None, alias="Authorization"),
) -> Principal:
    """Validate API key / bearer token server-side and return the caller Principal."""
    configured = _load_configured_tokens()
    if not configured:
        if config.ALLOW_UNAUTHENTICATED:
            return Principal(
                user_id="local",
                roles=frozenset({"admin", "uploader", "reader"}),
            )
        raise HTTPException(
            status_code=503,
            detail="Server authentication is not configured.",
        )

    provided = _extract_token(x_api_key, authorization)
    matched: Principal | None = None
    for secret, principal in configured:
        if provided and hmac.compare_digest(provided, secret):
            matched = principal

    if matched is None:
        raise HTTPException(
            status_code=401,
            detail="Invalid or missing API key.",
        )
    return matched


def require_uploader(
    principal: Principal = Depends(authenticate_request),
) -> Principal:
    """Require upload permission ('uploader' or 'admin')."""
    if not principal.can_upload:
        raise HTTPException(
            status_code=403,
            detail="Caller is not permitted to submit or modify reference videos.",
        )
    return principal


def require_admin(
    principal: Principal = Depends(authenticate_request),
) -> Principal:
    """Require admin permission."""
    if not principal.is_admin:
        raise HTTPException(
            status_code=403,
            detail="Administrator privileges required.",
        )
    return principal


def can_view_video(principal: Principal, video_doc: dict[str, Any] | None) -> bool:
    """Return True if *principal* may list or match against *video_doc*."""
    if principal.is_admin or video_doc is None:
        return True
    visibility = str(video_doc.get("visibility") or "public").lower()
    owner = str(video_doc.get("owner") or "system")
    return visibility == "public" or owner == principal.user_id


def require_manage_permission(
    principal: Principal,
    video_doc: dict[str, Any] | None,
) -> None:
    """Enforce owner-or-admin authorization for mutations/deletions."""
    if principal.is_admin:
        return
    owner = str((video_doc or {}).get("owner") or "system")
    if owner != principal.user_id:
        raise HTTPException(
            status_code=403,
            detail="You do not have permission to modify this reference video.",
        )
