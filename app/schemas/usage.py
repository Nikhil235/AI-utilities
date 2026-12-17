from pydantic import BaseModel


class UsageLimits(BaseModel):
    """Configured per-tenant rate limit and token quota."""

    requests_per_minute: int
    token_quota: int


class UsageResponse(BaseModel):
    """Per-tenant usage snapshot with remaining quota."""

    tenant_id: str
    requests: int
    input_tokens: int
    output_tokens: int
    total_tokens: int
    remaining_tokens: int
    limits: UsageLimits
