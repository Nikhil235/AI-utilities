from enum import StrEnum

from pydantic import BaseModel, Field, field_validator


class CodeTask(StrEnum):
    """Supported code assistant operations."""

    GENERATE = "generate"
    EXPLAIN = "explain"
    DEBUG = "debug"
    IMPROVE = "improve"


class CodeRequest(BaseModel):
    """Request payload for structured code assistance."""

    task: CodeTask
    language: str = Field(min_length=1, max_length=40)
    instructions: str = Field(min_length=5, max_length=10_000)
    code: str | None = Field(default=None, max_length=50_000)
    error_message: str | None = Field(default=None, max_length=5_000)
    target_python_version: str | None = None

    @field_validator("language", "instructions")
    @classmethod
    def reject_blank_fields(cls, value: str) -> str:
        """Reject whitespace-only language or instructions."""
        if not value.strip():
            raise ValueError("Field cannot be blank")
        return value


class CodeAssistance(BaseModel):
    """Structured code assistance output for UI and CI consumers."""

    explanation: str
    code: str | None = None
    issues: list[str] = Field(default_factory=list, max_length=20)
    improvements: list[str] = Field(default_factory=list, max_length=20)
    tests: list[str] = Field(default_factory=list, max_length=10)
    security_notes: list[str] = Field(default_factory=list, max_length=10)
