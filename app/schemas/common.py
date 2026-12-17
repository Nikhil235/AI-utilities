from typing import Any, Generic, TypeVar

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


class Usage(BaseModel):
    """Token accounting metadata returned with every AI utility response."""

    input_tokens: int
    output_tokens: int
    total_tokens: int
    model: str


class AIResponse(BaseModel, Generic[T]):
    """Standard API response envelope pairing typed results with token usage."""

    result: T
    usage: Usage


class ErrorDetail(BaseModel):
    """Structured error body for API failure responses."""

    code: str
    message: str
    details: list[dict[str, Any]] | None = None


class ErrorEnvelope(BaseModel):
    """Top-level error response envelope returned for every API error."""

    error: ErrorDetail
