from enum import StrEnum

from pydantic import BaseModel, Field, field_validator


class Formality(StrEnum):
    """Target formality level for translated text."""

    AUTO = "auto"
    FORMAL = "formal"
    INFORMAL = "informal"


class TranslationRequest(BaseModel):
    """Request payload for terminology-aware translation."""

    text: str = Field(min_length=1, max_length=50_000)
    target_language: str = Field(min_length=2, max_length=50)
    source_language: str | None = None
    formality: Formality = Formality.AUTO
    preserve_formatting: bool = True
    glossary: dict[str, str] = Field(default_factory=dict)

    @field_validator("text", "target_language")
    @classmethod
    def reject_blank_fields(cls, value: str) -> str:
        """Reject whitespace-only text or target language."""
        if not value.strip():
            raise ValueError("Field cannot be blank")
        return value


class Translation(BaseModel):
    """Structured translation output with detected language and uncertainty notes."""

    translated_text: str
    detected_source_language: str
    notes: list[str] = Field(default_factory=list, max_length=10)
