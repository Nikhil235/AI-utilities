import math
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
import structlog
from fastapi import FastAPI, Request, Response, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.ai_base import AIService
from app.config import Settings, get_settings
from app.exceptions import AIUtilityError
from app.logging import configure_logging, get_logger
from app.metrics import metrics
from app.opencode_client import OpenCodeService
from app.openrouter_client import OpenRouterService
from app.routers import code, summarize, tickets, tone, translate, usage
from app.usage import UsageTracker

logger = get_logger(__name__)

_READY_CACHE_SECONDS = 15.0
_DOCS_PATHS = frozenset({"/docs", "/redoc", "/openapi.json", "/docs/oauth2-redirect"})
_MULTIPART_OVERHEAD_BYTES = 64 * 1024
_SECURITY_HEADERS: dict[str, str] = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
}
_CONTENT_SECURITY_POLICY = (
    "default-src 'self'; script-src 'self'; "
    "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
    "font-src https://fonts.gstatic.com; img-src 'self' data:; "
    "connect-src 'self'; frame-ancestors 'none'; base-uri 'self'; form-action 'self'"
)


def _error_json(
    status_code: int,
    code: str,
    message: str,
    *,
    details: list[dict[str, Any]] | None = None,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    error: dict[str, Any] = {"code": code, "message": message}
    if details is not None:
        error["details"] = details
    return JSONResponse(status_code=status_code, content={"error": error}, headers=headers)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Initialize settings, logging, active AI backend, and usage tracker on startup."""
    settings = get_settings()
    configure_logging(settings.log_level)
    settings.validate_runtime()

    http_client: httpx.AsyncClient | None = None
    redis_client: httpx.AsyncClient | None = None
    ai_service: AIService
    provider = settings.active_provider

    if provider == "openrouter":
        api_key = settings.require_openrouter_api_key()
        http_client = httpx.AsyncClient(timeout=settings.openrouter_timeout_seconds)
        ai_service = OpenRouterService(
            http_client,
            api_key=api_key,
            model=settings.openrouter_model,
            base_url=settings.openrouter_base_url,
            site_url=settings.openrouter_site_url,
            app_name=settings.openrouter_app_name,
            max_input_characters=settings.max_input_characters,
            max_retries=settings.openrouter_max_retries,
        )
    else:
        cli_path = settings.resolve_opencode_cli()
        ai_service = OpenCodeService(
            cli_path=cli_path,
            model=settings.opencode_model,
            max_input_characters=settings.max_input_characters,
            standalone=settings.opencode_standalone,
            server_url=settings.opencode_server_url,
            max_retries=settings.opencode_max_retries,
            timeout_seconds=settings.opencode_timeout_seconds,
        )

    if settings.redis_url is not None and settings.redis_token is not None:
        redis_client = httpx.AsyncClient(timeout=httpx.Timeout(3.0))

    usage_tracker = UsageTracker(
        requests_per_minute=settings.rate_limit_requests_per_minute,
        token_quota=settings.tenant_token_quota,
        redis_url=settings.redis_url,
        redis_token=settings.redis_token,
        redis_client=redis_client,
    )
    app.state.settings = settings
    app.state.ai_service = ai_service
    app.state.usage_tracker = usage_tracker
    app.state.ready_cache = None
    logger.info(
        "service_started",
        environment=settings.environment,
        provider=provider,
        model=settings.active_model,
        auth_enabled=settings.auth_enabled,
        usage_backend=usage_tracker.backend_name,
    )
    if not settings.auth_enabled:
        logger.warning(
            "authentication_disabled",
            detail="Set API_KEYS to require API keys on protected endpoints",
        )
    try:
        yield
    finally:
        if http_client is not None:
            await http_client.aclose()
        if redis_client is not None:
            await redis_client.aclose()
        logger.info("service_stopped")


STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(
    title="AI Utilities API",
    version="1.1.0",
    lifespan=lifespan,
)

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.middleware("http")
async def security_headers_middleware(
    request: Request,
    call_next: Callable[[Request], Awaitable[Response]],
) -> Response:
    """Apply security headers, gate docs in production, and pre-check upload size."""
    settings: Settings | None = getattr(request.app.state, "settings", None)
    is_production = (
        settings is not None and settings.environment.strip().lower() == "production"
    )
    docs_allowed = not is_production or (settings is not None and settings.expose_docs)
    if request.url.path in _DOCS_PATHS and not docs_allowed:
        return _error_json(status.HTTP_404_NOT_FOUND, "NotFoundError", "Not Found")

    if settings is not None and request.url.path == "/v1/summarize/file":
        declared_length = request.headers.get("content-length")
        if declared_length is not None:
            try:
                declared_bytes = int(declared_length)
            except ValueError:
                declared_bytes = 0
            if declared_bytes > settings.max_upload_bytes + _MULTIPART_OVERHEAD_BYTES:
                return _error_json(
                    status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                    "InputTooLargeError",
                    f"Uploaded file exceeds the maximum allowed size of "
                    f"{settings.max_upload_bytes} bytes",
                )

    response = await call_next(request)
    for header, value in _SECURITY_HEADERS.items():
        if header not in response.headers:
            response.headers[header] = value
    if (
        "Content-Security-Policy" not in response.headers
        and request.url.path not in _DOCS_PATHS
    ):
        response.headers["Content-Security-Policy"] = _CONTENT_SECURITY_POLICY
    return response


@app.middleware("http")
async def request_context_middleware(
    request: Request,
    call_next: Callable[[Request], Awaitable[Response]],
) -> Response:
    """Bind a correlation request_id, record metrics, and log HTTP outcomes."""
    request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
    started = time.perf_counter()
    structlog.contextvars.clear_contextvars()
    structlog.contextvars.bind_contextvars(request_id=request_id)
    try:
        try:
            response = await call_next(request)
        except Exception:
            logger.exception(
                "unhandled_exception",
                method=request.method,
                path=request.url.path,
            )
            response = _error_json(
                status.HTTP_500_INTERNAL_SERVER_ERROR,
                "InternalServerError",
                "Internal server error",
            )

        latency_seconds = time.perf_counter() - started
        response.headers["X-Request-ID"] = request_id
        route = request.scope.get("route")
        route_path = str(getattr(route, "path", None) or "unmatched")
        metrics.observe_http_request(
            method=request.method,
            route=route_path,
            status_code=response.status_code,
            duration_seconds=latency_seconds,
        )
        logger.info(
            "http_request_completed",
            request_id=request_id,
            method=request.method,
            path=request.url.path,
            status_code=response.status_code,
            latency_ms=round(latency_seconds * 1000, 2),
        )
        return response
    finally:
        structlog.contextvars.clear_contextvars()


@app.exception_handler(AIUtilityError)
async def ai_error_handler(request: Request, exc: AIUtilityError) -> JSONResponse:
    """Return consistent JSON error envelopes for all AIUtilityError exceptions."""
    headers: dict[str, str] = dict(exc.headers or {})
    if exc.retry_after is not None:
        headers["Retry-After"] = str(max(1, math.ceil(exc.retry_after)))
    return _error_json(exc.status_code, type(exc).__name__, exc.detail, headers=headers)


@app.exception_handler(RequestValidationError)
async def validation_error_handler(
    request: Request, exc: RequestValidationError
) -> JSONResponse:
    """Map request validation failures to the standard error envelope without echoing input."""
    details: list[dict[str, Any]] = []
    for error in exc.errors():
        location = ".".join(str(part) for part in error.get("loc", ()))
        details.append(
            {
                "location": location,
                "message": str(error.get("msg", "Invalid value")),
                "type": str(error.get("type", "value_error")),
            }
        )
    return _error_json(
        422,
        "RequestValidationError",
        "Request validation failed",
        details=details,
    )


@app.exception_handler(StarletteHTTPException)
async def http_error_handler(
    request: Request, exc: StarletteHTTPException
) -> JSONResponse:
    """Map framework HTTP errors (404, 405, ...) to the standard error envelope."""
    code = {404: "NotFoundError", 405: "MethodNotAllowedError"}.get(
        exc.status_code, "HTTPException"
    )
    message = exc.detail if isinstance(exc.detail, str) else "HTTP error"
    return _error_json(
        exc.status_code,
        code,
        message,
        headers=dict(exc.headers) if exc.headers else None,
    )


@app.exception_handler(Exception)
async def unhandled_error_handler(request: Request, exc: Exception) -> JSONResponse:
    """Log unexpected failures and return a generic 500 envelope without internals."""
    logger.exception("unhandled_exception", method=request.method, path=request.url.path)
    return _error_json(
        status.HTTP_500_INTERNAL_SERVER_ERROR,
        "InternalServerError",
        "Internal server error",
    )


@app.get("/", include_in_schema=False)
async def ui_index() -> FileResponse:
    """Serve the AI Utilities web workbench."""
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health", status_code=status.HTTP_200_OK, tags=["Operations"])
async def health() -> dict[str, str]:
    """Liveness probe indicating the FastAPI process is running."""
    return {"status": "ok"}


@app.get("/ready", status_code=status.HTTP_200_OK, tags=["Operations"])
async def ready(request: Request) -> JSONResponse:
    """Readiness probe verifying configuration and provider reachability (cached briefly)."""
    ai_service = getattr(request.app.state, "ai_service", None)
    settings: Settings | None = getattr(request.app.state, "settings", None)
    tracker: UsageTracker | None = getattr(request.app.state, "usage_tracker", None)
    if ai_service is None or settings is None:
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={"status": "not_ready", "reason": "service not initialized"},
        )

    now = time.monotonic()
    cache = getattr(request.app.state, "ready_cache", None)
    healthy: bool
    reason: str
    if (
        isinstance(cache, dict)
        and now - float(cache.get("checked_at", 0.0)) < _READY_CACHE_SECONDS
    ):
        healthy = bool(cache.get("healthy"))
        reason = str(cache.get("reason", ""))
    else:
        healthy, reason = await ai_service.check_health()
        request.app.state.ready_cache = {
            "checked_at": now,
            "healthy": healthy,
            "reason": reason,
        }

    payload: dict[str, Any] = {
        "status": "ready" if healthy else "not_ready",
        "environment": settings.environment,
        "provider": settings.active_provider,
        "model": settings.active_model,
        "checks": {
            "provider": reason,
            "usage_backend": tracker.backend_name if tracker is not None else "unknown",
        },
    }
    if not healthy:
        payload["reason"] = reason
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content=payload,
        )
    return JSONResponse(status_code=status.HTTP_200_OK, content=payload)


@app.get("/metrics", include_in_schema=False, tags=["Operations"])
async def metrics_endpoint() -> PlainTextResponse:
    """Expose in-process Prometheus text metrics."""
    return PlainTextResponse(metrics.render(), media_type="text/plain; version=0.0.4")


app.include_router(summarize.router)
app.include_router(translate.router)
app.include_router(tone.router)
app.include_router(tickets.router)
app.include_router(code.router)
app.include_router(usage.router)
