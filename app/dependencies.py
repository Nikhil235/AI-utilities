from typing import cast

from fastapi import Depends, Header, Request

from app.ai_base import AIService
from app.config import Settings
from app.extractors import ContentExtractor
from app.services.code_assistant import CodeAssistant
from app.services.summarizer import Summarizer
from app.services.ticket_router import TicketRouter
from app.services.tone_controller import ToneController
from app.services.translator import Translator
from app.usage import UsageTracker


def get_tenant_id(
    request: Request,
    x_tenant_id: str | None = Header(default=None),
) -> str:
    """Resolve caller tenant identifier from X-Tenant-ID header or client host."""
    if x_tenant_id is not None and x_tenant_id.strip():
        return x_tenant_id.strip()
    if request.client is not None and request.client.host:
        return request.client.host
    return "anonymous"


def get_usage_tracker(request: Request) -> UsageTracker:
    """Return the application-scoped usage and rate-limit tracker."""
    return cast(UsageTracker, request.app.state.usage_tracker)


def enforce_tenant_limits(
    tenant_id: str = Depends(get_tenant_id),
    tracker: UsageTracker = Depends(get_usage_tracker),
) -> str:
    """Enforce per-tenant request rate limits and token quotas before invoking AI."""
    tracker.check_limits(tenant_id)
    return tenant_id


def get_ai_service(request: Request) -> AIService:
    """Return the application-scoped AIService implementation."""
    return cast(AIService, request.app.state.ai_service)


def get_summarizer(
    request: Request,
    ai: AIService = Depends(get_ai_service),
) -> Summarizer:
    """Construct a Summarizer wired to the shared AIService and configured input budget."""
    settings: Settings | None = getattr(request.app.state, "settings", None)
    max_chars = (
        max(1_000, min(90_000, settings.max_input_characters - 2_000))
        if settings is not None
        else 90_000
    )
    supadata_key = (
        settings.supadata_api_key.get_secret_value().strip()
        if settings is not None and settings.supadata_api_key is not None
        else None
    )
    proxy_url = (
        settings.youtube_proxy_url.get_secret_value().strip()
        if settings is not None and settings.youtube_proxy_url is not None
        else None
    )
    extractor = ContentExtractor(
        supadata_api_key=supadata_key,
        youtube_proxy_url=proxy_url,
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
