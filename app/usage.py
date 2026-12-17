import math
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

import httpx

from app.exceptions import QuotaExceededError
from app.logging import get_logger
from app.metrics import metrics
from app.schemas.common import Usage

logger = get_logger(__name__)

_REDIS_KEY_PREFIX = "aiu"
_RATE_WINDOW_SECONDS = 60


@dataclass
class TenantUsage:
    """Aggregated request and token counters for a tenant or utility."""

    requests: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0

    def snapshot(self) -> "TenantUsage":
        """Return an immutable-in-practice copy of the counters."""
        return TenantUsage(
            requests=self.requests,
            input_tokens=self.input_tokens,
            output_tokens=self.output_tokens,
            total_tokens=self.total_tokens,
        )


class UsageBackend(Protocol):
    """Storage backend enforcing per-tenant limits and accumulating token usage."""

    async def check_limits(self, tenant_id: str) -> None:
        """Reserve a request slot or raise QuotaExceededError when a limit is hit."""
        ...

    async def record(self, tenant_id: str, utility: str, usage: Usage) -> None:
        """Add completed token consumption for a tenant and utility."""
        ...

    async def get_tenant_usage(self, tenant_id: str) -> TenantUsage:
        """Return a snapshot of usage counters for a tenant."""
        ...

    async def get_utility_usage(self, utility: str) -> TenantUsage:
        """Return a snapshot of usage counters for a utility."""
        ...


class InMemoryUsageBackend:
    """Process-local sliding-window rate limiter and cumulative token quota tracker."""

    def __init__(
        self,
        *,
        requests_per_minute: int = 60,
        token_quota: int = 1_000_000,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self._requests_per_minute = requests_per_minute
        self._token_quota = token_quota
        self._clock: Callable[[], float] = clock or time.time
        self._request_windows: dict[str, deque[float]] = {}
        self._tenant_usage: dict[str, TenantUsage] = {}
        self._utility_usage: dict[str, TenantUsage] = {}

    def _prune_window(self, tenant_id: str, now: float) -> deque[float]:
        window = self._request_windows.get(tenant_id)
        if window is None:
            return deque()
        cutoff = now - _RATE_WINDOW_SECONDS
        while window and window[0] <= cutoff:
            window.popleft()
        if not window:
            self._request_windows.pop(tenant_id, None)
        return window

    def check_limits_sync(self, tenant_id: str) -> None:
        """Verify tenant has remaining per-minute capacity and token quota."""
        now = self._clock()
        window = self._prune_window(tenant_id, now)
        if len(window) >= self._requests_per_minute:
            retry_after = max(1, math.ceil(_RATE_WINDOW_SECONDS - (now - window[0])))
            raise QuotaExceededError(
                "Tenant request rate limit exceeded",
                retry_after=float(retry_after),
            )

        tenant_stats = self._tenant_usage.get(tenant_id)
        if tenant_stats is not None and tenant_stats.total_tokens >= self._token_quota:
            raise QuotaExceededError("Tenant token quota exceeded")

        window.append(now)
        self._request_windows[tenant_id] = window

    def record_sync(self, tenant_id: str, utility: str, usage: Usage) -> None:
        """Record completed token consumption for the tenant and utility."""
        tenant_stats = self._tenant_usage.setdefault(tenant_id, TenantUsage())
        utility_stats = self._utility_usage.setdefault(utility, TenantUsage())
        for bucket in (tenant_stats, utility_stats):
            bucket.requests += 1
            bucket.input_tokens += usage.input_tokens
            bucket.output_tokens += usage.output_tokens
            bucket.total_tokens += usage.total_tokens

    async def check_limits(self, tenant_id: str) -> None:
        self.check_limits_sync(tenant_id)

    async def record(self, tenant_id: str, utility: str, usage: Usage) -> None:
        self.record_sync(tenant_id, utility, usage)

    async def get_tenant_usage(self, tenant_id: str) -> TenantUsage:
        stats = self._tenant_usage.get(tenant_id)
        return stats.snapshot() if stats is not None else TenantUsage()

    async def get_utility_usage(self, utility: str) -> TenantUsage:
        stats = self._utility_usage.get(utility)
        return stats.snapshot() if stats is not None else TenantUsage()


class UsageTracker:
    """Async usage tracker with optional Redis-REST backend and in-memory fallback.

    When `redis_url`, `redis_token`, and `redis_client` are provided, limits and counters
    are stored in a Redis-compatible REST service (Upstash / Vercel KV) so they are shared
    across serverless instances and workers. If the remote backend fails, calls fall back
    to process-local enforcement rather than failing requests.
    """

    def __init__(
        self,
        *,
        requests_per_minute: int = 60,
        token_quota: int = 1_000_000,
        clock: Callable[[], float] | None = None,
        redis_url: str | None = None,
        redis_token: str | None = None,
        redis_client: httpx.AsyncClient | None = None,
    ) -> None:
        self._clock = clock or time.time
        self._local = InMemoryUsageBackend(
            requests_per_minute=requests_per_minute,
            token_quota=token_quota,
            clock=self._clock,
        )
        self._remote: RedisRestUsageBackend | None = None
        if redis_url and redis_token and redis_client is not None:
            self._remote = RedisRestUsageBackend(
                redis_client,
                url=redis_url,
                token=redis_token,
                requests_per_minute=requests_per_minute,
                token_quota=token_quota,
                clock=self._clock,
            )

    @property
    def backend_name(self) -> str:
        """Return the active primary storage backend identifier."""
        return "redis_rest" if self._remote is not None else "memory"

    def _warn_remote_failure(self, operation: str, exc: Exception) -> None:
        logger.warning(
            "usage_backend_failed",
            backend="redis_rest",
            operation=operation,
            error_code=type(exc).__name__,
        )

    async def check_limits(self, tenant_id: str) -> None:
        """Reserve tenant capacity, falling back to in-memory limits if Redis is unavailable."""
        if self._remote is not None:
            try:
                await self._remote.check_limits(tenant_id)
                return
            except QuotaExceededError:
                raise
            except Exception as exc:
                self._warn_remote_failure("check_limits", exc)
        await self._local.check_limits(tenant_id)

    async def record(self, tenant_id: str, utility: str, usage: Usage) -> None:
        """Record completed AI usage for metrics, then persist to the active backend."""
        metrics.record_ai_usage(utility, usage)
        if self._remote is not None:
            try:
                await self._remote.record(tenant_id, utility, usage)
                return
            except Exception as exc:
                self._warn_remote_failure("record", exc)
        await self._local.record(tenant_id, utility, usage)

    async def get_tenant_usage(self, tenant_id: str) -> TenantUsage:
        """Return tenant usage from the active backend (falling back to local counters)."""
        if self._remote is not None:
            try:
                return await self._remote.get_tenant_usage(tenant_id)
            except Exception as exc:
                self._warn_remote_failure("get_tenant_usage", exc)
        return await self._local.get_tenant_usage(tenant_id)

    async def get_utility_usage(self, utility: str) -> TenantUsage:
        """Return utility usage from the active backend (falling back to local counters)."""
        if self._remote is not None:
            try:
                return await self._remote.get_utility_usage(utility)
            except Exception as exc:
                self._warn_remote_failure("get_utility_usage", exc)
        return await self._local.get_utility_usage(utility)


class RedisRestUsageBackend:
    """Fixed-window rate limiter and token counters stored via a Redis REST pipeline API.

    Compatible with Upstash Redis REST and Vercel KV (commands are POSTed as JSON arrays and
    batched through `/pipeline`).
    """

    def __init__(
        self,
        client: httpx.AsyncClient,
        *,
        url: str,
        token: str,
        requests_per_minute: int,
        token_quota: int,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self._client = client
        self._url = url.rstrip("/")
        self._token = token
        self._requests_per_minute = requests_per_minute
        self._token_quota = token_quota
        self._clock: Callable[[], float] = clock or time.time

    @staticmethod
    def _rate_key(tenant_id: str, bucket: int) -> str:
        return f"{_REDIS_KEY_PREFIX}:rl:{tenant_id}:{bucket}"

    @staticmethod
    def _tenant_usage_key(tenant_id: str) -> str:
        return f"{_REDIS_KEY_PREFIX}:usage:tenant:{tenant_id}"

    @staticmethod
    def _utility_usage_key(utility: str) -> str:
        return f"{_REDIS_KEY_PREFIX}:usage:utility:{utility}"

    async def _pipeline(self, *commands: list[Any]) -> list[Any]:
        response = await self._client.post(
            f"{self._url}/pipeline",
            headers={"Authorization": f"Bearer {self._token}"},
            json=list(commands),
        )
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, list) or len(payload) != len(commands):
            raise RuntimeError("Unexpected response shape from Redis REST pipeline")
        results: list[Any] = []
        for item in payload:
            if not isinstance(item, dict) or item.get("error"):
                raise RuntimeError(f"Redis REST pipeline command failed: {item!r}")
            results.append(item.get("result"))
        return results

    @staticmethod
    def _parse_int(value: Any) -> int:
        try:
            return int(value or 0)
        except (TypeError, ValueError):
            return 0

    @classmethod
    def _parse_hash(cls, result: Any) -> TenantUsage:
        mapping: dict[str, Any] = {}
        if isinstance(result, list):
            for field, value in zip(result[0::2], result[1::2], strict=False):
                mapping[str(field)] = value
        elif isinstance(result, dict):
            mapping = {str(key): value for key, value in result.items()}
        return TenantUsage(
            requests=cls._parse_int(mapping.get("requests")),
            input_tokens=cls._parse_int(mapping.get("input_tokens")),
            output_tokens=cls._parse_int(mapping.get("output_tokens")),
            total_tokens=cls._parse_int(mapping.get("total_tokens")),
        )

    async def check_limits(self, tenant_id: str) -> None:
        now = self._clock()
        bucket = int(now // _RATE_WINDOW_SECONDS)
        rate_key = self._rate_key(tenant_id, bucket)
        usage_key = self._tenant_usage_key(tenant_id)
        results = await self._pipeline(
            ["INCR", rate_key],
            ["EXPIRE", rate_key, str(_RATE_WINDOW_SECONDS * 2)],
            ["HGET", usage_key, "total_tokens"],
        )
        request_count = self._parse_int(results[0])
        total_tokens = self._parse_int(results[2])
        if request_count > self._requests_per_minute:
            elapsed = now % _RATE_WINDOW_SECONDS
            retry_after = max(1, math.ceil(_RATE_WINDOW_SECONDS - elapsed))
            raise QuotaExceededError(
                "Tenant request rate limit exceeded",
                retry_after=float(retry_after),
            )
        if total_tokens >= self._token_quota:
            raise QuotaExceededError("Tenant token quota exceeded")

    async def record(self, tenant_id: str, utility: str, usage: Usage) -> None:
        tenant_key = self._tenant_usage_key(tenant_id)
        utility_key = self._utility_usage_key(utility)
        commands: list[list[Any]] = []
        for key in (tenant_key, utility_key):
            commands.extend(
                [
                    ["HINCRBY", key, "requests", "1"],
                    ["HINCRBY", key, "input_tokens", str(usage.input_tokens)],
                    ["HINCRBY", key, "output_tokens", str(usage.output_tokens)],
                    ["HINCRBY", key, "total_tokens", str(usage.total_tokens)],
                ]
            )
        await self._pipeline(*commands)

    async def get_tenant_usage(self, tenant_id: str) -> TenantUsage:
        results = await self._pipeline(["HGETALL", self._tenant_usage_key(tenant_id)])
        return self._parse_hash(results[0])

    async def get_utility_usage(self, utility: str) -> TenantUsage:
        results = await self._pipeline(["HGETALL", self._utility_usage_key(utility)])
        return self._parse_hash(results[0])
