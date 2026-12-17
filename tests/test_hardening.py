import json
import sys
from typing import Any

import httpx
import pytest
import structlog
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.auth import derive_tenant_id, parse_api_keys, resolve_tenant_id
from app.config import Settings
from app.dependencies import get_app_settings, get_summarizer
from app.exceptions import QuotaExceededError
from app.main import app
from app.opencode_client import OpenCodeService
from app.openrouter_client import OpenRouterService
from app.schemas.common import Usage
from app.usage import UsageTracker

MODEL_ID = "opencode/deepseek-v4.1-flash-free"
SUMMARY_PAYLOAD = {
    "text": "This is a sufficiently long test document for summarization. " * 3,
}
AUTH_KEYS = "acme:sk_acme_secret_123,sk_bare_secret_456"


def _auth_settings(**overrides: Any) -> Settings:
    values: dict[str, Any] = {"api_keys": AUTH_KEYS}
    values.update(overrides)
    return Settings(_env_file=None, **values)


# ---------------------------------------------------------------------------
# Authentication & tenant resolution
# ---------------------------------------------------------------------------


def test_api_key_parsing_and_constant_time_resolution() -> None:
    raw = "acme:sk_acme_secret_123\n beta : sk_beta_secret_456 , sk_bare_secret_789"
    entries = parse_api_keys(raw)
    assert [(entry.tenant_id, entry.secret) for entry in entries] == [
        ("acme", "sk_acme_secret_123"),
        ("beta", "sk_beta_secret_456"),
        (derive_tenant_id("sk_bare_secret_789"), "sk_bare_secret_789"),
    ]
    assert resolve_tenant_id(entries, "sk_beta_secret_456") == "beta"
    assert resolve_tenant_id(entries, "sk_wrong_secret_000") is None
    assert parse_api_keys(None) == ()
    assert parse_api_keys("   ") == ()

    with pytest.raises(ValueError, match="at least 8"):
        parse_api_keys("acme:short")
    with pytest.raises(ValueError, match="Duplicate"):
        parse_api_keys("sk_duplicate_secret_1,sk_duplicate_secret_1")
    with pytest.raises(ValueError, match="tenant"):
        parse_api_keys("bad tenant:sk_long_enough_secret")


def test_auth_requires_valid_key_and_binds_tenant(client: TestClient) -> None:
    app.dependency_overrides[get_app_settings] = lambda: _auth_settings()

    missing = client.post("/v1/summarize", json=SUMMARY_PAYLOAD)
    assert missing.status_code == 401
    assert missing.headers["WWW-Authenticate"] == "Bearer"
    assert missing.json()["error"]["code"] == "UnauthorizedError"

    wrong = client.post(
        "/v1/summarize",
        json=SUMMARY_PAYLOAD,
        headers={"Authorization": "Bearer sk_not_a_valid_key"},
    )
    assert wrong.status_code == 401
    assert wrong.json()["error"]["code"] == "UnauthorizedError"

    non_bearer = client.post(
        "/v1/summarize",
        json=SUMMARY_PAYLOAD,
        headers={"Authorization": "Basic sk_acme_secret_123"},
    )
    assert non_bearer.status_code == 401

    spoofed_headers = {"Authorization": "Bearer sk_acme_secret_123", "X-Tenant-ID": "spoofed"}
    ok = client.post("/v1/summarize", json=SUMMARY_PAYLOAD, headers=spoofed_headers)
    assert ok.status_code == 200

    usage_resp = client.get("/v1/usage", headers=spoofed_headers)
    assert usage_resp.status_code == 200
    usage_body = usage_resp.json()
    assert usage_body["tenant_id"] == "acme"
    assert usage_body["requests"] == 1
    assert usage_body["total_tokens"] == 165

    bare_headers = {"X-API-Key": "sk_bare_secret_456"}
    bare = client.post("/v1/summarize", json=SUMMARY_PAYLOAD, headers=bare_headers)
    assert bare.status_code == 200
    bare_usage = client.get("/v1/usage", headers=bare_headers).json()
    assert bare_usage["tenant_id"] == derive_tenant_id("sk_bare_secret_456")
    assert bare_usage["total_tokens"] == 165
    assert bare_usage["remaining_tokens"] == bare_usage["limits"]["token_quota"] - 165


def test_settings_validate_security_configuration() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, api_keys="acme:short")
    with pytest.raises(ValidationError):
        Settings(_env_file=None, api_keys="bad tenant!:sk_long_enough_secret")
    with pytest.raises(ValidationError):
        Settings(_env_file=None, upstash_redis_rest_url="https://example.upstash.io")
    with pytest.raises(ValidationError):
        Settings(_env_file=None, upstash_redis_rest_token="redis-token")

    configured = Settings(
        _env_file=None,
        upstash_redis_rest_url="https://example.upstash.io/",
        upstash_redis_rest_token=" redis-token ",
        api_keys=AUTH_KEYS,
    )
    assert configured.auth_enabled is True
    assert configured.redis_url == "https://example.upstash.io/"
    assert configured.redis_token == "redis-token"

    with pytest.raises(ValueError, match="API_KEYS"):
        Settings(_env_file=None, environment="production").validate_runtime()
    Settings(_env_file=None, environment="production", api_keys=AUTH_KEYS).validate_runtime()
    Settings(_env_file=None, environment="development").validate_runtime()


# ---------------------------------------------------------------------------
# Input size caps, headers, docs gating
# ---------------------------------------------------------------------------


def test_upload_size_limit_returns_413_envelope(client: TestClient) -> None:
    app.dependency_overrides[get_app_settings] = lambda: Settings(
        _env_file=None, max_upload_bytes=1024
    )
    oversized_pdf = b"%PDF-1.4\n" + (b"0" * 4096)
    resp = client.post(
        "/v1/summarize/file",
        files={"file": ("big.pdf", oversized_pdf, "application/pdf")},
    )
    assert resp.status_code == 413
    error = resp.json()["error"]
    assert error["code"] == "InputTooLargeError"
    assert "1024" in error["message"]

    # Requests whose declared body far exceeds the upload budget are rejected early.
    huge_upload = client.post(
        "/v1/summarize/file",
        files={"file": ("huge.pdf", b"%PDF-" + (b"0" * 200_000), "application/pdf")},
    )
    assert huge_upload.status_code == 413
    assert huge_upload.json()["error"]["code"] == "InputTooLargeError"


def test_security_headers_and_production_docs_gating(client: TestClient) -> None:
    ui = client.get("/")
    assert ui.status_code == 200
    assert ui.headers["X-Content-Type-Options"] == "nosniff"
    assert ui.headers["X-Frame-Options"] == "DENY"
    assert ui.headers["Referrer-Policy"] == "no-referrer"
    assert "script-src 'self'" in ui.headers["Content-Security-Policy"]

    assert client.get("/docs").status_code == 200

    original_settings = app.state.settings
    app.state.settings = Settings(
        _env_file=None,
        environment="production",
        api_keys=AUTH_KEYS,
    )
    try:
        blocked = client.get("/docs")
        assert blocked.status_code == 404
        assert blocked.json()["error"]["code"] == "NotFoundError"
        assert client.get("/openapi.json").status_code == 404
        assert client.get("/health").status_code == 200
    finally:
        app.state.settings = original_settings

    app.state.settings = Settings(
        _env_file=None,
        environment="production",
        api_keys=AUTH_KEYS,
        expose_docs=True,
    )
    try:
        assert client.get("/docs").status_code == 200
    finally:
        app.state.settings = original_settings


# ---------------------------------------------------------------------------
# Error envelope consistency
# ---------------------------------------------------------------------------


def test_error_envelopes_for_validation_http_and_unhandled_errors(
    client: TestClient,
) -> None:
    validation = client.post("/v1/summarize", json={"text": ""})
    assert validation.status_code == 422
    body = validation.json()
    assert body["error"]["code"] == "RequestValidationError"
    assert body["error"]["message"] == "Request validation failed"
    details = body["error"]["details"]
    assert isinstance(details, list) and details
    assert all({"location", "message", "type"} <= set(item) for item in details)
    assert all("input" not in item for item in details)

    not_found = client.get("/does-not-exist")
    assert not_found.status_code == 404
    assert not_found.json() == {"error": {"code": "NotFoundError", "message": "Not Found"}}

    method_not_allowed = client.delete("/v1/summarize")
    assert method_not_allowed.status_code == 405
    assert method_not_allowed.json()["error"]["code"] == "MethodNotAllowedError"

    class ExplodingSummarizer:
        async def summarize(self, request: Any) -> Any:
            raise RuntimeError("secret internal detail")

    app.dependency_overrides[get_summarizer] = lambda: ExplodingSummarizer()
    boom = client.post("/v1/summarize", json=SUMMARY_PAYLOAD)
    assert boom.status_code == 500
    assert boom.headers["X-Request-ID"]
    assert boom.json() == {
        "error": {"code": "InternalServerError", "message": "Internal server error"}
    }
    assert "secret internal detail" not in boom.text


# ---------------------------------------------------------------------------
# Observability: metrics, usage endpoint, readiness
# ---------------------------------------------------------------------------


def test_metrics_usage_and_ready_endpoints(client: TestClient) -> None:
    assert client.get("/health").status_code == 200
    created = client.post(
        "/v1/summarize", json=SUMMARY_PAYLOAD, headers={"X-Tenant-ID": "acme"}
    )
    assert created.status_code == 200

    metrics_resp = client.get("/metrics")
    assert metrics_resp.status_code == 200
    assert "text/plain" in metrics_resp.headers["content-type"]
    text = metrics_resp.text
    assert 'ai_utilities_http_requests_total{method="GET",route="/health",status="200"}' in text
    assert 'ai_utilities_ai_requests_total{utility="summarize"}' in text
    assert 'ai_utilities_ai_tokens_total{utility="summarize"}' in text
    assert "ai_utilities_http_request_duration_seconds_bucket" in text
    duration_labels = '{method="POST",route="/v1/summarize"}'
    assert f"ai_utilities_http_request_duration_seconds_count{duration_labels}" in text

    usage_resp = client.get("/v1/usage", headers={"X-Tenant-ID": "acme"})
    assert usage_resp.status_code == 200
    usage_body = usage_resp.json()
    assert usage_body["tenant_id"] == "acme"
    assert usage_body["requests"] == 1
    assert usage_body["input_tokens"] == 120
    assert usage_body["output_tokens"] == 45
    assert usage_body["total_tokens"] == 165
    assert usage_body["remaining_tokens"] == usage_body["limits"]["token_quota"] - 165
    assert usage_body["limits"]["requests_per_minute"] >= 1

    ready = client.get("/ready")
    assert ready.status_code == 200
    ready_body = ready.json()
    assert ready_body["status"] == "ready"
    assert ready_body["checks"] == {"provider": "ok", "usage_backend": "memory"}


def test_ready_reports_unhealthy_provider_and_caches_result(client: TestClient) -> None:
    original_service = app.state.ai_service
    calls = 0

    class UnhealthyService:
        async def check_health(self) -> tuple[bool, str]:
            nonlocal calls
            calls += 1
            return False, "OpenRouter authentication failed"

    app.state.ai_service = UnhealthyService()
    app.state.ready_cache = None
    try:
        first = client.get("/ready")
        assert first.status_code == 503
        assert first.json()["status"] == "not_ready"
        assert first.json()["reason"] == "OpenRouter authentication failed"

        second = client.get("/ready")
        assert second.status_code == 503
        assert calls == 1
    finally:
        app.state.ai_service = original_service
        app.state.ready_cache = None


async def test_provider_health_checks() -> None:
    seen_paths: list[str] = []

    def ok_handler(request: httpx.Request) -> httpx.Response:
        seen_paths.append(request.url.path)
        assert request.headers["authorization"] == "Bearer sk_test_secret_123"
        return httpx.Response(200, json={"data": {"label": "test"}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(ok_handler)) as client:
        service = OpenRouterService(
            client,
            api_key="sk_test_secret_123",
            base_url="https://openrouter.example.test/api/v1",
        )
        assert await service.check_health() == (True, "ok")
    assert seen_paths == ["/api/v1/key"]

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda req: httpx.Response(401, json={}))
    ) as client:
        service = OpenRouterService(client, api_key="sk_test_secret_123")
        healthy, detail = await service.check_health()
        assert healthy is False
        assert "authentication" in detail

    def down_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("down", request=request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(down_handler)) as client:
        service = OpenRouterService(client, api_key="sk_test_secret_123")
        healthy, detail = await service.check_health()
        assert healthy is False
        assert "unreachable" in detail

    opencode_ok = OpenCodeService(
        cli_path=sys.executable, model=MODEL_ID, max_input_characters=1000
    )
    assert await opencode_ok.check_health() == (True, "ok")

    opencode_missing = OpenCodeService(
        cli_path="Z:/definitely/missing/opencode-cli.exe",
        model=MODEL_ID,
        max_input_characters=1000,
    )
    healthy, detail = await opencode_missing.check_health()
    assert healthy is False
    assert "not found" in detail


# ---------------------------------------------------------------------------
# Redis REST usage backend
# ---------------------------------------------------------------------------


class _FakeRedisRest:
    """Minimal in-memory emulation of the Upstash Redis REST pipeline endpoint."""

    def __init__(self) -> None:
        self.values: dict[str, str] = {}
        self.hashes: dict[str, dict[str, int]] = {}
        self.fail = False
        self.seen_auth_headers: list[str | None] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        if self.fail:
            raise httpx.ConnectError("redis down", request=request)
        self.seen_auth_headers.append(request.headers.get("authorization"))
        assert request.url.path == "/pipeline"
        commands = json.loads(request.content)
        return httpx.Response(
            200, json=[{"result": self._execute(command)} for command in commands]
        )

    def _execute(self, command: list[Any]) -> Any:
        name = str(command[0]).upper()
        if name == "INCR":
            key = str(command[1])
            value = int(self.values.get(key, "0")) + 1
            self.values[key] = str(value)
            return value
        if name == "EXPIRE":
            return 1
        if name == "HGET":
            return self.hashes.get(str(command[1]), {}).get(str(command[2]), "0")
        if name == "HINCRBY":
            bucket = self.hashes.setdefault(str(command[1]), {})
            field = str(command[2])
            bucket[field] = bucket.get(field, 0) + int(command[3])
            return bucket[field]
        if name == "HGETALL":
            flat: list[str] = []
            for field, value in self.hashes.get(str(command[1]), {}).items():
                flat.extend([field, str(value)])
            return flat
        raise AssertionError(f"Unexpected Redis command: {command}")


async def test_usage_tracker_uses_redis_backend_and_falls_back_on_outage() -> None:
    fake = _FakeRedisRest()
    now = 120.0

    async with httpx.AsyncClient(transport=httpx.MockTransport(fake.handler)) as client:
        tracker = UsageTracker(
            requests_per_minute=2,
            token_quota=100,
            clock=lambda: now,
            redis_url="https://redis.example.test",
            redis_token="redis-token",
            redis_client=client,
        )
        assert tracker.backend_name == "redis_rest"

        await tracker.check_limits("acme")
        await tracker.check_limits("acme")
        with pytest.raises(QuotaExceededError) as rate_exc:
            await tracker.check_limits("acme")
        assert rate_exc.value.retry_after == 60.0
        assert fake.values["aiu:rl:acme:2"] == "3"

        await tracker.record(
            "acme",
            "summarize",
            Usage(input_tokens=60, output_tokens=40, total_tokens=100, model=MODEL_ID),
        )
        tenant_stats = await tracker.get_tenant_usage("acme")
        assert (tenant_stats.requests, tenant_stats.total_tokens) == (1, 100)
        utility_stats = await tracker.get_utility_usage("summarize")
        assert (utility_stats.input_tokens, utility_stats.output_tokens) == (60, 40)
        assert set(fake.seen_auth_headers) == {"Bearer redis-token"}

        now += 61.0
        with pytest.raises(QuotaExceededError, match="token quota"):
            await tracker.check_limits("acme")

        # Redis outage: rate limits still enforced locally and no secrets are logged.
        fake.fail = True
        fallback = UsageTracker(
            requests_per_minute=1,
            token_quota=1_000,
            clock=lambda: now,
            redis_url="https://redis.example.test",
            redis_token="redis-token",
            redis_client=client,
        )
        with structlog.testing.capture_logs() as logs:
            await fallback.check_limits("beta")
            with pytest.raises(QuotaExceededError):
                await fallback.check_limits("beta")
            await fallback.record(
                "beta",
                "translate",
                Usage(input_tokens=10, output_tokens=5, total_tokens=15, model=MODEL_ID),
            )
            beta_stats = await fallback.get_tenant_usage("beta")
        assert beta_stats.total_tokens == 15
        assert any(entry.get("event") == "usage_backend_failed" for entry in logs)
        assert "redis-token" not in repr(logs)
