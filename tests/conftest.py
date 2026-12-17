import sys
from collections.abc import Iterator
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import BaseModel

from app.ai_base import AIResult
from app.config import get_settings
from app.dependencies import (
    get_code_assistant,
    get_summarizer,
    get_ticket_router,
    get_tone_controller,
    get_translator,
    get_usage_tracker,
)
from app.main import app
from app.schemas.code import CodeAssistance, CodeRequest
from app.schemas.summarize import Summary, SummaryRequest, SummaryStyle
from app.schemas.tickets import Department, Priority, TicketClassification, TicketRequest
from app.schemas.tone import ToneRequest, ToneRewrite
from app.schemas.translate import Translation, TranslationRequest
from app.usage import UsageTracker


class FakeOpenCodeService:
    """Test double capturing calls to structured_completion without hitting OpenCode."""

    def __init__(self, result: AIResult[Any]) -> None:
        self.result = result
        self.calls: list[dict[str, Any]] = []

    async def structured_completion(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[BaseModel],
        temperature: float = 0.2,
        utility: str = "unknown",
    ) -> AIResult[Any]:
        self.calls.append(
            {
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
                "response_model": response_model,
                "temperature": temperature,
                "utility": utility,
            }
        )
        return self.result

    async def check_health(self) -> tuple[bool, str]:
        return True, "ok"


class FakeSummarizer:
    """Fake Summarizer returning deterministic structured output."""

    async def summarize(self, request: SummaryRequest) -> AIResult[Summary]:
        return AIResult(
            data=Summary(
                title="Test summary",
                summary="A concise test summary.",
                key_points=["Point one"],
                action_items=[] if not request.include_action_items else ["Review notes"],
                topics=["testing"],
                confidence=0.95,
            ),
            input_tokens=120,
            output_tokens=45,
            total_tokens=165,
            model="opencode/deepseek-v4.1-flash-free",
        )

    async def summarize_pdf(
        self,
        pdf_bytes: bytes,
        *,
        filename: str,
        style: SummaryStyle,
        max_bullet_points: int,
        include_action_items: bool,
    ) -> AIResult[Summary]:
        return AIResult(
            data=Summary(
                title=f"PDF: {filename}",
                summary="A concise PDF summary.",
                key_points=["PDF point one"],
                action_items=[] if not include_action_items else ["Review PDF"],
                topics=["pdf"],
                confidence=0.95,
                source_type="pdf",
                source_url=filename,
            ),
            input_tokens=150,
            output_tokens=50,
            total_tokens=200,
            model="opencode/deepseek-v4.1-flash-free",
        )


class FakeTranslator:
    """Fake Translator returning deterministic structured output."""

    async def translate(self, request: TranslationRequest) -> AIResult[Translation]:
        return AIResult(
            data=Translation(
                translated_text=f"[{request.target_language}] {request.text}",
                detected_source_language=request.source_language or "en",
                notes=[],
            ),
            input_tokens=80,
            output_tokens=30,
            total_tokens=110,
            model="opencode/deepseek-v4.1-flash-free",
        )


class FakeToneController:
    """Fake ToneController returning deterministic structured output."""

    async def rewrite(self, request: ToneRequest) -> AIResult[ToneRewrite]:
        return AIResult(
            data=ToneRewrite(
                rewritten_text=f"({request.target_tone.value}) {request.text}",
                changes_made=["Adjusted tone"],
                preserved_meaning=True,
            ),
            input_tokens=70,
            output_tokens=35,
            total_tokens=105,
            model="opencode/deepseek-v4.1-flash-free",
        )


class FakeTicketRouter:
    """Fake TicketRouter returning deterministic structured output."""

    async def route(self, request: TicketRequest) -> AIResult[TicketClassification]:
        return AIResult(
            data=TicketClassification(
                department=Department.TECHNICAL_SUPPORT,
                priority=Priority.HIGH if request.customer_is_enterprise else Priority.MEDIUM,
                category="api_error",
                confidence=0.92,
                summary="API timeout issue reported",
                routing_rationale="Matches technical support API troubleshooting.",
                suggested_first_response="Thanks for reaching out; we are investigating.",
                escalation_required=False,
            ),
            input_tokens=95,
            output_tokens=60,
            total_tokens=155,
            model="opencode/deepseek-v4.1-flash-free",
        )


class FakeCodeAssistant:
    """Fake CodeAssistant returning deterministic structured output."""

    async def assist(self, request: CodeRequest) -> AIResult[CodeAssistance]:
        return AIResult(
            data=CodeAssistance(
                explanation=f"Handled {request.task.value} for {request.language}.",
                code="def add(a: int, b: int) -> int:\n    return a + b\n",
                issues=[],
                improvements=["Add docstring"],
                tests=["assert add(1, 2) == 3"],
                security_notes=[],
            ),
            input_tokens=110,
            output_tokens=75,
            total_tokens=185,
            model="opencode/deepseek-v4.1-flash-free",
        )


@pytest.fixture(autouse=True)
def _test_env(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Ensure AI provider settings resolve cleanly in tests without mutating import state."""
    monkeypatch.setenv("AI_PROVIDER", "opencode")
    monkeypatch.setenv("OPENCODE_CLI_PATH", sys.executable)
    monkeypatch.setenv("OPENCODE_MODEL", "opencode/deepseek-v4.1-flash-free")
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("VERCEL", raising=False)
    monkeypatch.delenv("API_KEYS", raising=False)
    monkeypatch.delenv("UPSTASH_REDIS_REST_URL", raising=False)
    monkeypatch.delenv("UPSTASH_REDIS_REST_TOKEN", raising=False)
    monkeypatch.setenv("ENVIRONMENT", "development")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture
def usage_tracker() -> UsageTracker:
    """Provide an isolated UsageTracker per test."""
    return UsageTracker(requests_per_minute=60, token_quota=1_000_000)


@pytest.fixture
def client(usage_tracker: UsageTracker) -> Iterator[TestClient]:
    """Provide a FastAPI TestClient with all AI service dependencies overridden."""
    app.dependency_overrides[get_usage_tracker] = lambda: usage_tracker
    app.dependency_overrides[get_summarizer] = lambda: FakeSummarizer()
    app.dependency_overrides[get_translator] = lambda: FakeTranslator()
    app.dependency_overrides[get_tone_controller] = lambda: FakeToneController()
    app.dependency_overrides[get_ticket_router] = lambda: FakeTicketRouter()
    app.dependency_overrides[get_code_assistant] = lambda: FakeCodeAssistant()

    with TestClient(app) as test_client:
        yield test_client

    app.dependency_overrides.clear()
