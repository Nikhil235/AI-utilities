import asyncio
import json
import sys
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest
import structlog
from fastapi.testclient import TestClient
from pydantic import BaseModel, ValidationError

from app.ai_base import (
    AIResult,
    build_strict_json_schema,
    extract_json_payload,
    validate_structured_output,
)
from app.config import Settings
from app.dependencies import get_summarizer, get_usage_tracker
from app.exceptions import (
    InputTooLargeError,
    ModelOutputError,
    QuotaExceededError,
    RateLimitExceededError,
    UpstreamAuthError,
    UpstreamServiceError,
    UpstreamTimeoutError,
)
from app.logging import configure_logging
from app.main import app
from app.opencode_client import OpenCodeService
from app.openrouter_client import OpenRouterService
from app.schemas.common import Usage
from app.schemas.summarize import Summary
from app.schemas.tickets import Department, Priority, TicketClassification
from app.usage import UsageTracker

MODEL_ID = "opencode/deepseek-v4.1-flash-free"
OPENROUTER_MODEL = "openrouter/free"


class _DummyOutput(BaseModel):
    value: str


class _FakeProcess:
    """Minimal asyncio subprocess test double for OpenCode CLI invocations."""

    def __init__(
        self,
        *,
        stdout: bytes = b"",
        stderr: bytes = b"",
        returncode: int = 0,
        hang: bool = False,
    ) -> None:
        self._stdout = stdout
        self._stderr = stderr
        self.returncode = returncode
        self._hang = hang
        self.killed = False
        self.waited = False
        self.received_input: bytes = b""

    async def communicate(self, input: bytes | None = None) -> tuple[bytes, bytes]:
        self.received_input = input or b""
        if self._hang:
            await asyncio.sleep(5)
        return self._stdout, self._stderr

    def kill(self) -> None:
        self.killed = True

    async def wait(self) -> int:
        self.waited = True
        return -9


def _ndjson_success(
    text: str, *, input_tokens: int = 10, output_tokens: int = 5, reasoning: int = 0
) -> bytes:
    events = [
        {"type": "step_start", "part": {"type": "step-start"}},
        {"type": "text", "part": {"type": "text", "text": text}},
        {
            "type": "step_finish",
            "part": {
                "type": "step-finish",
                "reason": "stop",
                "tokens": {
                    "input": input_tokens,
                    "output": output_tokens,
                    "reasoning": reasoning,
                },
            },
        },
    ]
    return "\n".join(json.dumps(ev) for ev in events).encode("utf-8")


def test_settings_provider_selection_and_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENCODE_MODEL", "   ")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)

    monkeypatch.setenv("OPENCODE_MODEL", MODEL_ID)
    monkeypatch.setenv("OPENCODE_CLI_PATH", "Z:/definitely/missing/opencode-cli.exe")
    settings = Settings(_env_file=None)
    with pytest.raises(ValueError, match="OPENCODE_CLI_PATH"):
        settings.resolve_opencode_cli()

    monkeypatch.setenv("OPENCODE_CLI_PATH", sys.executable)
    assert Settings(_env_file=None).resolve_opencode_cli() == sys.executable

    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("VERCEL", raising=False)
    monkeypatch.setenv("AI_PROVIDER", "auto")
    local_settings = Settings(_env_file=None)
    assert local_settings.active_provider == "opencode"
    with pytest.raises(ValueError, match="OPENROUTER_API_KEY"):
        local_settings.require_openrouter_api_key()

    monkeypatch.setenv("VERCEL", "1")
    assert Settings(_env_file=None).active_provider == "openrouter"
    monkeypatch.delenv("VERCEL", raising=False)

    monkeypatch.setenv("OPENROUTER_API_KEY", "test-openrouter-key")
    cloud_settings = Settings(_env_file=None)
    assert cloud_settings.active_provider == "openrouter"
    assert cloud_settings.active_model == OPENROUTER_MODEL
    assert cloud_settings.require_openrouter_api_key() == "test-openrouter-key"


async def test_openrouter_service_parses_response_and_falls_back_from_json_object() -> None:
    seen_payloads: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_payloads.append(body)
        if len(seen_payloads) == 1:
            return httpx.Response(
                400,
                json={"error": {"message": "response_format json_object is not supported"}},
            )
        return httpx.Response(
            200,
            json={
                "model": "deepseek/deepseek-chat-v3:free",
                "choices": [{"message": {"content": '```json\n{"value": "from-or"}\n```'}}],
                "usage": {"prompt_tokens": 25, "completion_tokens": 11, "total_tokens": 36},
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        service = OpenRouterService(
            client,
            api_key="test-openrouter-key",
            model=OPENROUTER_MODEL,
            max_retries=0,
        )
        result = await service.structured_completion(
            system_prompt="sys",
            user_prompt="hello openrouter",
            response_model=_DummyOutput,
            utility="summarize",
        )

    assert len(seen_payloads) == 2
    assert "response_format" in seen_payloads[0]
    assert "response_format" not in seen_payloads[1]
    assert result.data.value == "from-or"
    assert result.input_tokens == 25
    assert result.output_tokens == 11
    assert result.total_tokens == 36
    assert result.model == "deepseek/deepseek-chat-v3:free"


async def test_openrouter_service_maps_errors_retries_and_preserves_log_hygiene() -> None:
    configure_logging("INFO")

    # 1. Input limit
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda req: httpx.Response(200, json={}))
    ) as client:
        small_svc = OpenRouterService(
            client,
            api_key="test-secret-key",
            max_input_characters=5,
        )
        with pytest.raises(InputTooLargeError):
            await small_svc.structured_completion(
                system_prompt="sys",
                user_prompt="123456",
                response_model=_DummyOutput,
            )

    # 2. 429 with Retry-After
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda req: httpx.Response(429, headers={"Retry-After": "9"}, json={})
        )
    ) as client:
        rate_svc = OpenRouterService(client, api_key="test-secret-key", max_retries=0)
        with pytest.raises(RateLimitExceededError) as rate_exc:
            await rate_svc.structured_completion(
                system_prompt="sys",
                user_prompt="hi",
                response_model=_DummyOutput,
            )
        assert rate_exc.value.status_code == 429
        assert rate_exc.value.retry_after == 9.0

    # 3. 401 auth error
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda req: httpx.Response(401, json={}))
    ) as client:
        auth_svc = OpenRouterService(client, api_key="test-secret-key", max_retries=0)
        with pytest.raises(UpstreamAuthError) as auth_exc:
            await auth_svc.structured_completion(
                system_prompt="sys",
                user_prompt="hi",
                response_model=_DummyOutput,
            )
        assert auth_exc.value.status_code == 502

    # 4. Timeout
    def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("read timed out", request=request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(timeout_handler)) as client:
        timeout_svc = OpenRouterService(client, api_key="test-secret-key", max_retries=0)
        with pytest.raises(UpstreamTimeoutError):
            await timeout_svc.structured_completion(
                system_prompt="sys",
                user_prompt="hi",
                response_model=_DummyOutput,
            )

    # 5. Malformed JSON output
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda req: httpx.Response(
                200,
                json={"choices": [{"message": {"content": "{not json"}}]},
            )
        )
    ) as client:
        bad_svc = OpenRouterService(client, api_key="test-secret-key", max_retries=0)
        with pytest.raises(ModelOutputError):
            await bad_svc.structured_completion(
                system_prompt="sys",
                user_prompt="hi",
                response_model=_DummyOutput,
            )

    # 6. Retry on 503 + log hygiene
    attempts = 0

    def retry_handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(503, json={})
        return httpx.Response(
            200,
            json={
                "model": OPENROUTER_MODEL,
                "choices": [{"message": {"content": '{"value": "recovered"}'}}],
                "usage": {"prompt_tokens": 8, "completion_tokens": 4, "total_tokens": 12},
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(retry_handler)) as client:
        retry_svc = OpenRouterService(
            client,
            api_key="test-secret-key-do-not-log",
            max_retries=1,
            retry_wait_base=0.0,
        )
        with structlog.testing.capture_logs() as logs:
            res = await retry_svc.structured_completion(
                system_prompt="SECRET_SYS_PROMPT",
                user_prompt="CONFIDENTIAL_USER_CONTENT",
                response_model=_DummyOutput,
                utility="translate",
            )
        assert attempts == 2
        assert res.data.value == "recovered"
        serialized_logs = repr(logs)
        assert "SECRET_SYS_PROMPT" not in serialized_logs
        assert "CONFIDENTIAL_USER_CONTENT" not in serialized_logs
        assert "test-secret-key-do-not-log" not in serialized_logs


async def test_opencode_service_enforces_input_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spawn_mock = AsyncMock()
    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn_mock)
    service = OpenCodeService(
        cli_path=sys.executable,
        model=MODEL_ID,
        max_input_characters=10,
        max_retries=0,
    )

    with pytest.raises(InputTooLargeError):
        await service.structured_completion(
            system_prompt="sys",
            user_prompt="x" * 11,
            response_model=_DummyOutput,
            utility="test",
        )
    assert spawn_mock.await_count == 0


async def test_opencode_service_parses_fenced_json_and_token_counts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    proc = _FakeProcess(
        stdout=_ndjson_success('```json\n{"value": "ok"}\n```', input_tokens=42, output_tokens=8),
        returncode=0,
    )
    spawn_mock = AsyncMock(return_value=proc)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn_mock)

    service = OpenCodeService(
        cli_path=sys.executable,
        model=MODEL_ID,
        max_input_characters=1000,
        max_retries=0,
    )
    result = await service.structured_completion(
        system_prompt="sys",
        user_prompt="hello",
        response_model=_DummyOutput,
        utility="summarize",
    )

    assert result.data.value == "ok"
    assert result.input_tokens == 42
    assert result.output_tokens == 8
    assert result.total_tokens == 50
    assert result.model == MODEL_ID
    assert b"hello" in proc.received_input


async def test_opencode_service_maps_timeout_and_kills_subprocess(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    proc = _FakeProcess(hang=True)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", AsyncMock(return_value=proc))

    service = OpenCodeService(
        cli_path=sys.executable,
        model=MODEL_ID,
        max_input_characters=1000,
        max_retries=0,
        timeout_seconds=0.05,
    )
    with pytest.raises(UpstreamTimeoutError) as exc_info:
        await service.structured_completion(
            system_prompt="sys",
            user_prompt="hello",
            response_model=_DummyOutput,
        )
    assert exc_info.value.status_code == 504
    assert proc.killed is True
    assert proc.waited is True


async def test_opencode_service_maps_rate_limit_auth_service_and_invalid_outputs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rate_proc = _FakeProcess(stderr=b"HTTP 429 Too Many Requests", returncode=1)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", AsyncMock(return_value=rate_proc))
    rate_svc = OpenCodeService(
        cli_path=sys.executable,
        model=MODEL_ID,
        max_input_characters=1000,
        max_retries=0,
    )
    with pytest.raises(RateLimitExceededError) as rate_info:
        await rate_svc.structured_completion(
            system_prompt="sys",
            user_prompt="hello",
            response_model=_DummyOutput,
        )
    assert rate_info.value.status_code == 429

    auth_event = json.dumps({"type": "error", "error": {"message": "403 Forbidden"}}).encode()
    auth_proc = _FakeProcess(stdout=auth_event, returncode=1)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", AsyncMock(return_value=auth_proc))
    with pytest.raises(UpstreamAuthError) as auth_info:
        await rate_svc.structured_completion(
            system_prompt="sys",
            user_prompt="hello",
            response_model=_DummyOutput,
        )
    assert auth_info.value.status_code == 502

    fail_proc = _FakeProcess(stderr=b"network reset", returncode=1)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", AsyncMock(return_value=fail_proc))
    with pytest.raises(UpstreamServiceError) as svc_info:
        await rate_svc.structured_completion(
            system_prompt="sys",
            user_prompt="hello",
            response_model=_DummyOutput,
        )
    assert svc_info.value.status_code == 503

    empty_proc = _FakeProcess(stdout=_ndjson_success(""), returncode=0)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", AsyncMock(return_value=empty_proc))
    with pytest.raises(ModelOutputError) as empty_info:
        await rate_svc.structured_completion(
            system_prompt="sys",
            user_prompt="hello",
            response_model=_DummyOutput,
        )
    assert empty_info.value.status_code == 502

    bad_proc = _FakeProcess(stdout=_ndjson_success("{not json"), returncode=0)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", AsyncMock(return_value=bad_proc))
    with pytest.raises(ModelOutputError) as bad_info:
        await rate_svc.structured_completion(
            system_prompt="sys",
            user_prompt="hello",
            response_model=_DummyOutput,
        )
    assert bad_info.value.status_code == 502


async def test_opencode_service_retry_succeeds_and_never_logs_raw_content(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    configure_logging("INFO")
    fail_proc = _FakeProcess(stderr=b"temporary 503 error", returncode=1)
    good_proc = _FakeProcess(
        stdout=_ndjson_success('{"value": "ok"}', input_tokens=10, output_tokens=3, reasoning=2),
        returncode=0,
    )
    spawn_mock = AsyncMock(side_effect=[fail_proc, good_proc])
    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn_mock)

    service = OpenCodeService(
        cli_path=sys.executable,
        model=MODEL_ID,
        max_input_characters=1000,
        max_retries=1,
        retry_wait_base=0.0,
    )

    secret_customer_prompt = "CONFIDENTIAL_SSN_123_45_6789"
    with structlog.testing.capture_logs() as logs:
        result = await service.structured_completion(
            system_prompt="SECRET_SYSTEM_PROMPT",
            user_prompt=secret_customer_prompt,
            response_model=_DummyOutput,
            utility="summarize",
        )

    assert spawn_mock.await_count == 2
    assert result.data.value == "ok"
    assert result.total_tokens == 15
    serialized_logs = repr(logs)
    assert "CONFIDENTIAL_SSN_123_45_6789" not in serialized_logs
    assert "SECRET_SYSTEM_PROMPT" not in serialized_logs
    assert any(entry.get("event") == "ai_request_completed" for entry in logs)


async def test_usage_tracker_enforces_rate_limit_and_token_quota() -> None:
    now = 1000.0
    tracker = UsageTracker(requests_per_minute=2, token_quota=100, clock=lambda: now)

    await tracker.check_limits("tenant-a")
    await tracker.check_limits("tenant-a")
    with pytest.raises(QuotaExceededError) as rate_exc:
        await tracker.check_limits("tenant-a")
    assert rate_exc.value.status_code == 429
    assert rate_exc.value.retry_after is not None

    await tracker.record(
        "tenant-a",
        "summarize",
        Usage(input_tokens=60, output_tokens=40, total_tokens=100, model=MODEL_ID),
    )
    now += 61.0
    with pytest.raises(QuotaExceededError) as quota_exc:
        await tracker.check_limits("tenant-a")
    assert quota_exc.value.status_code == 429


def test_error_handler_envelope_and_retry_after_header(client: TestClient) -> None:
    class FailingSummarizer:
        async def summarize(self, request: Any) -> AIResult[Summary]:
            raise RateLimitExceededError(retry_after=7.2)

    app.dependency_overrides[get_summarizer] = lambda: FailingSummarizer()
    response = client.post(
        "/v1/summarize",
        json={"text": "This is a sufficiently long test document for summarization. " * 3},
    )
    assert response.status_code == 429
    assert response.headers["Retry-After"] == "8"
    assert response.json() == {
        "error": {
            "code": "RateLimitExceededError",
            "message": "Upstream rate limit exceeded",
        }
    }


async def test_tenant_quota_enforced_through_api(client: TestClient) -> None:
    restricted_tracker = UsageTracker(requests_per_minute=1, token_quota=1_000)
    app.dependency_overrides[get_usage_tracker] = lambda: restricted_tracker

    payload = {"text": "This is a sufficiently long test document for summarization. " * 3}
    first = client.post("/v1/summarize", json=payload, headers={"X-Tenant-ID": "acme"})
    assert first.status_code == 200
    assert (await restricted_tracker.get_tenant_usage("acme")).total_tokens == 165

    second = client.post("/v1/summarize", json=payload, headers={"X-Tenant-ID": "acme"})
    assert second.status_code == 429
    assert second.json()["error"]["code"] == "QuotaExceededError"


def test_health_ready_and_request_id_echo(client: TestClient) -> None:
    health_resp = client.get("/health", headers={"X-Request-ID": "req-123"})
    assert health_resp.status_code == 200
    assert health_resp.json() == {"status": "ok"}
    assert health_resp.headers["X-Request-ID"] == "req-123"

    ready_resp = client.get("/ready")
    assert ready_resp.status_code == 200
    assert ready_resp.json()["status"] == "ready"
    assert ready_resp.json()["model"] == MODEL_ID
    assert "X-Request-ID" in ready_resp.headers


def test_root_serves_ui_html(client: TestClient) -> None:
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "/static/app.js" in response.text

    js_response = client.get("/static/app.js")
    assert js_response.status_code == 200


def _assert_strict_schema_clean(node: Any) -> None:
    if isinstance(node, dict):
        forbidden_keys = (
            "$defs",
            "$ref",
            "default",
            "title",
            "maxItems",
            "minItems",
            "minimum",
            "maximum",
        )
        for forbidden in forbidden_keys:
            assert forbidden not in node
        if "properties" in node:
            assert node.get("additionalProperties") is False
            assert node.get("required") == list(node["properties"].keys())
            for prop_schema in node["properties"].values():
                _assert_strict_schema_clean(prop_schema)
        if "items" in node:
            _assert_strict_schema_clean(node["items"])
        if "anyOf" in node:
            for option in node["anyOf"]:
                _assert_strict_schema_clean(option)
    elif isinstance(node, list):
        for item in node:
            _assert_strict_schema_clean(item)


def test_extract_json_strict_schema_and_normalization() -> None:
    # 1. Thinking block containing braces + prose around fenced JSON
    raw_with_think = (
        '<think>Consider {"draft": true} before answering.</think>\n'
        "Here is the final answer:\n"
        '```json\n{"value": "final"}\n```\n'
        "Hope that helps!"
    )
    assert json.loads(extract_json_payload(raw_with_think)) == {"value": "final"}
    assert validate_structured_output(raw_with_think, _DummyOutput).value == "final"

    # 2. Single-key wrapper, null defaults, over-length list, percentage confidence
    wrapped_summary = json.dumps(
        {
            "summary": {
                "title": "Demo Video",
                "summary": "Overview of the talk.",
                "key_points": [f"Point {i}" for i in range(17)],
                "action_items": None,
                "topics": None,
                "confidence": 85,
            }
        }
    )
    parsed_summary = validate_structured_output(wrapped_summary, Summary)
    assert parsed_summary.title == "Demo Video"
    assert len(parsed_summary.key_points) == 15
    assert parsed_summary.action_items == []
    assert parsed_summary.topics == []
    assert parsed_summary.confidence == pytest.approx(0.85)

    # 3. Null confidence falls back to default 1.0
    null_conf_summary = json.dumps(
        {
            "title": "Title",
            "summary": "Body",
            "key_points": ["One"],
            "confidence": None,
        }
    )
    assert validate_structured_output(null_conf_summary, Summary).confidence == 1.0

    # 4. StrEnum casing/spaces normalization for TicketClassification
    ticket_json = json.dumps(
        {
            "department": "Technical Support",
            "priority": "HIGH",
            "category": "outage",
            "confidence": 0.92,
            "summary": "API is down",
            "routing_rationale": "Production outage",
            "suggested_first_response": "We are investigating.",
            "escalation_required": True,
        }
    )
    ticket = validate_structured_output(ticket_json, TicketClassification)
    assert ticket.department is Department.TECHNICAL_SUPPORT
    assert ticket.priority is Priority.HIGH

    # 5. Strict JSON Schema generation
    summary_schema = build_strict_json_schema(Summary)
    ticket_schema = build_strict_json_schema(TicketClassification)
    _assert_strict_schema_clean(summary_schema)
    _assert_strict_schema_clean(ticket_schema)
    assert "title" in summary_schema["properties"]
    assert ticket_schema["properties"]["department"]["enum"] == [d.value for d in Department]
    assert ticket_schema["properties"]["priority"]["enum"] == [p.value for p in Priority]
    assert any(
        opt == {"type": "null"} for opt in summary_schema["properties"]["source_url"]["anyOf"]
    )


async def test_openrouter_cascades_response_format_modes() -> None:
    seen_payloads: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_payloads.append(body)
        if len(seen_payloads) == 1:
            return httpx.Response(
                404,
                json={"error": {"message": "No endpoints support json_schema"}},
            )
        if len(seen_payloads) == 2:
            return httpx.Response(
                400,
                json={"error": {"message": "response_format json_object unsupported"}},
            )
        return httpx.Response(
            200,
            json={
                "model": "test/free-model",
                "choices": [{"message": {"content": '{"value": "cascaded"}'}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        service = OpenRouterService(
            client,
            api_key="test-openrouter-key",
            model=OPENROUTER_MODEL,
            max_retries=0,
        )
        result = await service.structured_completion(
            system_prompt="sys",
            user_prompt="hello",
            response_model=_DummyOutput,
        )

    assert len(seen_payloads) == 3
    assert seen_payloads[0]["response_format"]["type"] == "json_schema"
    assert seen_payloads[0]["response_format"]["json_schema"]["strict"] is True
    assert seen_payloads[1]["response_format"] == {"type": "json_object"}
    assert "response_format" not in seen_payloads[2]
    assert result.data.value == "cascaded"


async def test_openrouter_retries_invalid_output_and_falls_back_to_reasoning() -> None:
    configure_logging("INFO")
    seen_payloads: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_payloads.append(body)
        if len(seen_payloads) == 1:
            return httpx.Response(
                200,
                json={
                    "model": "liquid/lfm-3-1.7b:free",
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {"content": "Sorry, here is broken {json"},
                        }
                    ],
                },
            )
        return httpx.Response(
            200,
            json={
                "model": "google/gemma-3-27b-it:free",
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "content": "",
                            "reasoning": '{"value": "from-reasoning"}',
                        },
                    }
                ],
                "usage": {"prompt_tokens": 12, "completion_tokens": 6, "total_tokens": 18},
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        service = OpenRouterService(
            client,
            api_key="test-secret-api-key",
            model=OPENROUTER_MODEL,
            max_retries=1,
            retry_wait_base=0.0,
        )
        with structlog.testing.capture_logs() as logs:
            result = await service.structured_completion(
                system_prompt="SECRET_SYS_PROMPT",
                user_prompt="SECRET_USER_DATA",
                response_model=_DummyOutput,
                temperature=0.4,
                utility="summarize",
            )

    assert len(seen_payloads) == 2
    assert seen_payloads[0]["temperature"] == 0.4
    assert seen_payloads[1]["temperature"] == 0.0
    assert "Previous output failed JSON schema validation" in (
        seen_payloads[1]["messages"][0]["content"]
    )
    assert result.data.value == "from-reasoning"
    assert result.model == "google/gemma-3-27b-it:free"

    assert any(entry.get("event") == "ai_output_retry" for entry in logs)
    serialized_logs = repr(logs)
    assert "SECRET_SYS_PROMPT" not in serialized_logs
    assert "SECRET_USER_DATA" not in serialized_logs
    assert "test-secret-api-key" not in serialized_logs
    assert "broken {json" not in serialized_logs
