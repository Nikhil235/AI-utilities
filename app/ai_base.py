import json
import re
from dataclasses import dataclass
from typing import Generic, Protocol, TypeVar

from pydantic import BaseModel

from app.schemas.common import Usage

T = TypeVar("T", bound=BaseModel)

_FENCE_RE = re.compile(r"^```(?:json)?\s*\n?(.*?)\n?```$", re.DOTALL | re.IGNORECASE)


@dataclass(frozen=True)
class AIResult(Generic[T]):
    """Typed structured output paired with token and model accounting."""

    data: T
    input_tokens: int
    output_tokens: int
    total_tokens: int
    model: str

    def to_usage(self) -> Usage:
        """Convert accounting fields into the public Usage schema."""
        return Usage(
            input_tokens=self.input_tokens,
            output_tokens=self.output_tokens,
            total_tokens=self.total_tokens,
            model=self.model,
        )


class AIService(Protocol):
    """Protocol implemented by all AI provider backends."""

    async def structured_completion(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
        temperature: float = 0.2,
        utility: str = "unknown",
    ) -> AIResult[T]:
        """Run a structured completion and return validated Pydantic output with usage."""
        ...

    async def check_health(self) -> tuple[bool, str]:
        """Return (healthy, detail) describing provider reachability and configuration."""
        ...


def build_schema_system_prompt(system_prompt: str, response_model: type[BaseModel]) -> str:
    """Append strict JSON-only output instructions and JSON Schema to a system prompt."""
    schema_json = json.dumps(response_model.model_json_schema(), indent=2)
    return (
        f"{system_prompt}\n\n"
        "Strict output requirements:\n"
        "- Respond ONLY with a single raw JSON object that conforms strictly to the JSON Schema "
        "below.\n"
        "- Do NOT wrap the JSON in markdown code fences or include any commentary.\n\n"
        f"JSON Schema:\n{schema_json}"
    )


def extract_json_payload(raw_text: str) -> str:
    """Extract a JSON object string from raw model output, stripping optional code fences."""
    cleaned = raw_text.strip()
    fence_match = _FENCE_RE.match(cleaned)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    if cleaned.startswith("{") and cleaned.endswith("}"):
        return cleaned

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if 0 <= start < end:
        return cleaned[start : end + 1]
    return cleaned
