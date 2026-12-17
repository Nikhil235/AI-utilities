import re
from typing import cast

from fastapi import Depends, Header, Request
from pydantic import SecretStr

from app.ai_base import AIService
from app.auth import resolve_tenant_id
from app.config import Settings, get_settings
from app.exceptions import UnauthorizedError
from app.extractors import ContentExtractor
from app.services.code_assistant import CodeAssistant
from app.services.summarizer import Summarizer
from app.services.ticket_router import TicketRouter
from app.services.tone_controller import ToneController
from app.services.translator import Translator
from app.usage import UsageTracker

_TENANT_HEADER_SANITIZER = re.compile(r"[^A-Za-z0-9._@-]+")
_MAX_TENANT_ID_LENGTH = 64


def _secret_or_none(value: SecretStr | None) -> str | None:
    if value is None:
        return None
    stripped = value.get_secret_value().strip()
    return stripped or None


def _extract_api_key(authorization: str | None, x_api_key: str | None) -> str | None:
    if authorization is not None:
        scheme, _, credentials = authorization.partition(" ")
        if scheme.lower() == "bearer" and credentials.strip():
            return credentials.strip()
    if x_api_key is not None and x_api_key.strip():
        return x_api_key.strip()
    return None


def _sanitize_tenant(value: str) -> str:
    return _TENANT_HEADER_SANITIZER.sub("-", value.strip())[:_MAX_TENANT_ID_LENGTH].strip("-")


def get_app_settings(request: Request) -> Settings:
    """Return application settings initialized at startup, falling back to cached settings."""
    settings: Settings | None = getattr(request.app.state, "settings", None)
    return settings if settings is not None else get_settings()


def get_tenant_id(
    request: Request,
    settings: Settings = Depends(get_app_settings),
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    x_tenant_id: str | None = Header(default=None),
) -> str:
    """Resolve the caller tenant.

    When API keys are configured, the tenant is bound to the presented key and the
    client-controlled X-Tenant-ID header is ignored. Without configured keys (local
    development), the sanitized X-Tenant-ID header or client host is used.
    """
    entries = settings.api_key_entries
    if entries:
        secret = _extract_api_key(authorization, x_api_key)
        if secret is None:
            raise UnauthorizedError(
                "Missing API key; supply Authorization: Bearer <key> or X-API-Key"
            )
        tenant_id = resolve_tenant_id(entries, secret)
        if tenant_id is None:
            raise UnauthorizedError("Invalid API key")
        return tenant_id

    if x_tenant_id is not None:
        sanitized = _sanitize_tenant(x_tenant_id)
        if sanitized:
            return sanitized
    if request.client is not None and request.client.host:
        return request.client.host
    return "anonymous"


def get_usage_tracker(request: Request) -> UsageTracker:
    """Return the application-scoped usage and rate-limit tracker."""
    return cast(UsageTracker, request.app.state.usage_tracker)


async def enforce_tenant_limits(
    tenant_id: str = Depends(get_tenant_id),
    tracker: UsageTracker = Depends(get_usage_tracker),
) -> str:
    """Enforce per-tenant request rate limits and token quotas before invoking AI."""
    await tracker.check_limits(tenant_id)
    return tenant_id


def get_ai_service(request: Request) -> AIService:
    """Return the application-scoped AIService implementation."""
    return cast(AIService, request.app.state.ai_service)


def get_summarizer(
    ai: AIService = Depends(get_ai_service),
    settings: Settings = Depends(get_app_settings),
) -> Summarizer:
    """Construct a Summarizer wired to the shared AIService and configured budgets."""
    max_chars = max(1_000, min(90_000, settings.max_input_characters - 2_000))
    extractor = ContentExtractor(
        supadata_api_key=_secret_or_none(settings.supadata_api_key),
        youtube_proxy_url=_secret_or_none(settings.youtube_proxy_url),
        max_download_bytes=settings.max_download_bytes,
        timeout_seconds=settings.extractor_timeout_seconds,
    )
    return Summarizer(ai, extractor=extractor, max_extracted_chars=max_chars)


def get_translator(ai: AIService = Depends(get_ai_service)) -> Translator:
    """Construct a Translator wired to the shared AIService."""
    return Translator(ai)


def get_tone_controller(ai: AIService = Depends(get_ai_service)) -> ToneController:
    """Construct a ToneController wired to the shared AIService."""
    return ToneController(ai)


def get_ticket_router(ai: AIService = Depends(get_ai_service)) -> TicketRouter:
    """Construct a TicketRouter wired to the shared AIService."""
    return TicketRouter(ai)


def get_code_assistant(ai: AIService = Depends(get_ai_service)) -> CodeAssistant:
    """Construct a CodeAssistant wired to the shared AIService."""
    return CodeAssistant(ai)
