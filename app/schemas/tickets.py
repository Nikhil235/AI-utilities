from enum import StrEnum

from pydantic import BaseModel, Field, field_validator


class Department(StrEnum):
    """Target support departments for automated ticket routing."""

    BILLING = "billing"
    TECHNICAL_SUPPORT = "technical_support"
    ACCOUNT_SECURITY = "account_security"
    SALES = "sales"
    PRODUCT_FEEDBACK = "product_feedback"
    GENERAL = "general"


class Priority(StrEnum):
    """Support ticket urgency tiers."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    URGENT = "urgent"


class TicketRequest(BaseModel):
    """Request payload for support ticket classification and routing."""

    subject: str = Field(min_length=3, max_length=300)
    body: str = Field(min_length=10, max_length=20_000)
    customer_plan: str | None = None
    customer_is_enterprise: bool = False

    @field_validator("subject", "body")
    @classmethod
    def reject_blank_fields(cls, value: str) -> str:
        """Reject whitespace-only subject or ticket body."""
        if not value.strip():
            raise ValueError("Field cannot be blank")
        return value


class TicketClassification(BaseModel):
    """Structured ticket routing decision and suggested first response."""

    department: Department
    priority: Priority
    category: str
    confidence: float = Field(ge=0, le=1)
    summary: str
    routing_rationale: str
    suggested_first_response: str
    escalation_required: bool
