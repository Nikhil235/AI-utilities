import math
import time
from collections import defaultdict, deque
from collections.abc import Callable
from dataclasses import dataclass

from app.exceptions import QuotaExceededError
from app.schemas.common import Usage


@dataclass
class TenantUsage:
    """Aggregated request and token counters for a tenant or utility."""

    requests: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0


class UsageTracker:
    """In-memory sliding-window rate limiter and cumulative token quota tracker."""

    def __init__(
        self,
        *,
        requests_per_minute: int = 60,
        token_quota: int = 1_000_000,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self._requests_per_minute = requests_per_minute
        self._token_quota = token_quota
        self._clock: Callable[[], float] = clock or time.monotonic
        self._request_windows: dict[str, deque[float]] = defaultdict(deque)
        self._tenant_usage: dict[str, TenantUsage] = defaultdict(TenantUsage)
        self._utility_usage: dict[str, TenantUsage] = defaultdict(TenantUsage)

    def _prune_window(self, tenant_id: str, now: float) -> deque[float]:
        window = self._request_windows[tenant_id]
        cutoff = now - 60.0
        while window and window[0] <= cutoff:
            window.popleft()
        return window

    def check_limits(self, tenant_id: str) -> None:
        """Verify tenant has remaining per-minute request capacity and token quota."""
        now = self._clock()
        window = self._prune_window(tenant_id, now)
        if len(window) >= self._requests_per_minute:
            retry_after = max(1, math.ceil(60.0 - (now - window[0])))
            raise QuotaExceededError(
                "Tenant request rate limit exceeded",
                retry_after=float(retry_after),
            )

        tenant_stats = self._tenant_usage[tenant_id]
        if tenant_stats.total_tokens >= self._token_quota:
            raise QuotaExceededError("Tenant token quota exceeded")

        window.append(now)

    def record(self, tenant_id: str, utility: str, usage: Usage) -> None:
        """Record completed token consumption for the tenant and utility."""
        for bucket in (self._tenant_usage[tenant_id], self._utility_usage[utility]):
            bucket.requests += 1
            bucket.input_tokens += usage.input_tokens
            bucket.output_tokens += usage.output_tokens
            bucket.total_tokens += usage.total_tokens

    def get_tenant_usage(self, tenant_id: str) -> TenantUsage:
        """Return a snapshot of usage counters for a tenant."""
        stats = self._tenant_usage[tenant_id]
        return TenantUsage(
            requests=stats.requests,
            input_tokens=stats.input_tokens,
            output_tokens=stats.output_tokens,
            total_tokens=stats.total_tokens,
        )

    def get_utility_usage(self, utility: str) -> TenantUsage:
        """Return a snapshot of usage counters for a utility."""
        stats = self._utility_usage[utility]
        return TenantUsage(
            requests=stats.requests,
            input_tokens=stats.input_tokens,
            output_tokens=stats.output_tokens,
            total_tokens=stats.total_tokens,
        )
