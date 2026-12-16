import math
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
import structlog
from fastapi import FastAPI, Request, Response, status
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.ai_base import AIService
from app.config import Settings, get_settings
from app.exceptions import AIUtilityError
from app.logging import configure_logging, get_logger
from app.opencode_client import OpenCodeService
from app.openrouter_client import OpenRouterService
from app.routers import code, summarize, tickets, tone, translate
from app.usage import UsageTracker

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Initialize settings, logging, active AI backend, and usage tracker on startup."""
    settings = get_settings()
    configure_logging(settings.log_level)

    http_client: httpx.AsyncClient | None = None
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

    app.state.settings = settings
    app.state.ai_service = ai_service
    app.state.usage_tracker = UsageTracker(
        requests_per_minute=settings.rate_limit_requests_per_minute,
        token_quota=settings.tenant_token_quota,
    )
    logger.info(
        "service_started",
        environment=settings.environment,
        provider=provider,
        model=settings.active_model,
    )
    try:
        yield
    finally:
        if http_client is not None:
            await http_client.aclose()
        logger.info("service_stopped")


STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(
    title="AI Utilities API",
    version="1.0.0",
    lifespan=lifespan,
)

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.middleware("http")
async def request_context_middleware(
    request: Request,
    call_next: Callable[[Request], Awaitable[Response]],
) -> Response:
    """Bind a correlation request_id and log HTTP outcome without touching payloads."""
    request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
    started = time.perf_counter()
    structlog.contextvars.clear_contextvars()
    structlog.contextvars.bind_contextvars(request_id=request_id)
    try:
        response = await call_next(request)
    finally:
        structlog.contextvars.clear_contextvars()

    latency_ms = round((time.perf_counter() - started) * 1000, 2)
    response.headers["X-Request-ID"] = request_id
    logger.info(
        "http_request_completed",
        request_id=request_id,
        method=request.method,
        path=request.url.path,
        status_code=response.status_code,
        latency_ms=latency_ms,
    )
    return response


@app.exception_handler(AIUtilityError)
async def ai_error_handler(request: Request, exc: AIUtilityError) -> JSONResponse:
    """Return consistent JSON error envelopes for all AIUtilityError exceptions."""
    headers: dict[str, str] = {}
    if exc.retry_after is not None:
        headers["Retry-After"] = str(max(1, math.ceil(exc.retry_after)))
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": {"code": type(exc).__name__, "message": exc.detail}},
        headers=headers,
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
    """Readiness probe verifying configuration and shared AI service initialization."""
    ai_service = getattr(request.app.state, "ai_service", None)
    settings: Settings | None = getattr(request.app.state, "settings", None)
    if ai_service is None or settings is None:
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={"status": "not_ready"},
        )
    return JSONResponse(
        status_code=status.HTTP_200_OK,
        content={
            "status": "ready",
            "environment": settings.environment,
            "provider": settings.active_provider,
            "model": settings.active_model,
        },
    )


app.include_router(summarize.router)
app.include_router(translate.router)
app.include_router(tone.router)
app.include_router(tickets.router)
app.include_router(code.router)
