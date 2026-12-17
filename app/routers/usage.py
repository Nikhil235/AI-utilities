from fastapi import APIRouter, Depends

from app.config import Settings
from app.dependencies import get_app_settings, get_tenant_id, get_usage_tracker
from app.schemas.usage import UsageLimits, UsageResponse
from app.usage import UsageTracker

router = APIRouter(prefix="/v1/usage", tags=["Usage"])


@router.get(
    "",
    response_model=UsageResponse,
    summary="Show tenant usage and remaining quota",
)
async def get_usage(
    tenant_id: str = Depends(get_tenant_id),
    tracker: UsageTracker = Depends(get_usage_tracker),
    settings: Settings = Depends(get_app_settings),
) -> UsageResponse:
    """Return cumulative token usage, request count, and remaining quota for the tenant."""
    stats = await tracker.get_tenant_usage(tenant_id)
    quota = settings.tenant_token_quota
    return UsageResponse(
        tenant_id=tenant_id,
        requests=stats.requests,
        input_tokens=stats.input_tokens,
        output_tokens=stats.output_tokens,
        total_tokens=stats.total_tokens,
        remaining_tokens=max(0, quota - stats.total_tokens),
        limits=UsageLimits(
            requests_per_minute=settings.rate_limit_requests_per_minute,
            token_quota=quota,
        ),
    )
