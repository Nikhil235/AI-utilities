from enum import StrEnum

from pydantic import BaseModel, Field, field_validator


class Tone(StrEnum):
    """Supported target writing tones."""

    PROFESSIONAL = "professional"
    FRIENDLY = "friendly"
    FORMAL = "formal"
    CASUAL = "casual"
    PERSUASIVE = "persuasive"
    EMPATHETIC = "empathetic"
    DIRECT = "direct"


class ToneRequest(BaseModel):
    """Request payload for tone rewriting."""

    text: str = Field(min_length=1, max_length=20_000)
    target_tone: Tone
    audience: str | None = None
    max_words: int | None = Field(default=None, ge=10, le=5_000)
    preserve_facts: bool = True

    @field_validator("text")
    @classmethod
    def reject_blank_text(cls, value: str) -> str:
        """Reject whitespace-only source text."""
        if not value.strip():
            raise ValueError("Text cannot be blank")
        return value


class ToneRewrite(BaseModel):
    """Structured tone-rewrite result with change summary."""

    rewritten_text: str
    changes_made: list[str] = Field(max_length=10)
    preserved_meaning: bool
