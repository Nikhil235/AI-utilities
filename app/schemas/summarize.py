from enum import StrEnum

from pydantic import BaseModel, Field, field_validator


class SummaryStyle(StrEnum):
    """Supported summarization verbosity modes."""

    BRIEF = "brief"
    DETAILED = "detailed"
    EXECUTIVE = "executive"


class SummaryRequest(BaseModel):
    """Request payload for document or URL summarization."""

    text: str = Field(min_length=1, max_length=100_000)
    style: SummaryStyle = SummaryStyle.BRIEF
    max_bullet_points: int = Field(default=5, ge=1, le=15)
    include_action_items: bool = True

    @field_validator("text")
    @classmethod
    def reject_blank_text(cls, value: str) -> str:
        """Reject whitespace-only documents."""
        if not value.strip():
            raise ValueError("Text cannot be blank")
        return value


class Summary(BaseModel):
    """Structured summarization output returned by the model."""

    title: str
    summary: str
    key_points: list[str] = Field(max_length=15)
    action_items: list[str] = Field(default_factory=list, max_length=15)
    topics: list[str] = Field(default_factory=list, max_length=10)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    source_type: str = "text"
    source_url: str | None = None
