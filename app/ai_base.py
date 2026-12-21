import json
import re
import types
from dataclasses import dataclass
from enum import Enum
from typing import Any, Generic, Protocol, TypeVar, Union, get_args, get_origin

from pydantic import BaseModel, ValidationError

from app.schemas.common import Usage

T = TypeVar("T", bound=BaseModel)

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_FENCED_BLOCK_RE = re.compile(r"```(?:json)?\s*\n?(.*?)\n?```", re.DOTALL | re.IGNORECASE)
_STRICT_SCHEMA_KEYS = frozenset(
    {
        "type",
        "properties",
        "required",
        "additionalProperties",
        "items",
        "enum",
        "anyOf",
        "description",
    }
)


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


def build_strict_json_schema(response_model: type[BaseModel]) -> dict[str, Any]:
    """Convert a Pydantic model schema into an OpenRouter/OpenAI strict JSON Schema."""
    raw_schema = response_model.model_json_schema()
    raw_defs = raw_schema.get("$defs")
    defs: dict[str, Any] = raw_defs if isinstance(raw_defs, dict) else {}

    def _clean(node: Any, active_refs: frozenset[str]) -> Any:
        if isinstance(node, list):
            return [_clean(item, active_refs) for item in node]
        if not isinstance(node, dict):
            return node

        ref = node.get("$ref")
        if isinstance(ref, str) and ref.startswith("#/$defs/"):
            ref_name = ref.removeprefix("#/$defs/")
            target = defs.get(ref_name)
            if isinstance(target, dict) and ref_name not in active_refs:
                merged: dict[str, Any] = dict(target)
                for key, value in node.items():
                    if key != "$ref":
                        merged[key] = value
                return _clean(merged, active_refs | {ref_name})

        cleaned: dict[str, Any] = {}
        for key, value in node.items():
            if key not in _STRICT_SCHEMA_KEYS:
                continue
            if key == "properties" and isinstance(value, dict):
                cleaned[key] = {
                    prop_name: _clean(prop_schema, active_refs)
                    for prop_name, prop_schema in value.items()
                }
            elif key == "items":
                cleaned[key] = _clean(value, active_refs)
            elif key == "anyOf" and isinstance(value, list):
                cleaned[key] = [_clean(option, active_refs) for option in value]
            else:
                cleaned[key] = value

        props = cleaned.get("properties")
        if isinstance(props, dict):
            cleaned["additionalProperties"] = False
            cleaned["required"] = list(props.keys())

        return cleaned

    result = _clean(raw_schema, frozenset())
    return result if isinstance(result, dict) else {}


def _strip_thinking(raw_text: str) -> str:
    return _THINK_BLOCK_RE.sub("", raw_text).strip()


def _scan_json_objects(text: str) -> list[dict[str, Any]]:
    decoder = json.JSONDecoder()
    found: list[dict[str, Any]] = []
    pos = 0
    length = len(text)

    while pos < length:
        brace = text.find("{", pos)
        if brace < 0:
            break
        try:
            obj, end = decoder.raw_decode(text, brace)
        except json.JSONDecodeError:
            pos = brace + 1
            continue
        if isinstance(obj, dict):
            found.append(obj)
        pos = end

    found.reverse()
    return found


def extract_json_candidates(raw_text: str) -> list[dict[str, Any]]:
    """Extract candidate JSON objects ordered from highest to lowest priority."""
    cleaned = _strip_thinking(raw_text)
    if not cleaned:
        return []

    seen: set[str] = set()
    candidates: list[dict[str, Any]] = []

    def _add(obj: Any) -> None:
        if not isinstance(obj, dict):
            return
        fingerprint = json.dumps(obj, sort_keys=True, ensure_ascii=False)
        if fingerprint not in seen:
            seen.add(fingerprint)
            candidates.append(obj)

    try:
        _add(json.loads(cleaned))
    except json.JSONDecodeError:
        pass

    fenced_matches = list(_FENCED_BLOCK_RE.finditer(cleaned))
    for match in reversed(fenced_matches):
        inner = match.group(1).strip()
        if not inner:
            continue
        try:
            _add(json.loads(inner))
        except json.JSONDecodeError:
            for obj in _scan_json_objects(inner):
                _add(obj)

    for obj in _scan_json_objects(cleaned):
        _add(obj)

    return candidates


def extract_json_payload(raw_text: str) -> str:
    """Extract a JSON object string from raw model output, stripping thinking and code fences."""
    cleaned = _strip_thinking(raw_text)
    candidates = extract_json_candidates(raw_text)
    if candidates:
        return json.dumps(candidates[0], ensure_ascii=False)

    fenced_matches = list(_FENCED_BLOCK_RE.finditer(cleaned))
    if fenced_matches:
        return fenced_matches[-1].group(1).strip()

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if 0 <= start < end:
        return cleaned[start : end + 1]
    return cleaned


def _unwrap_annotation(annotation: Any) -> tuple[Any, bool]:
    origin = get_origin(annotation)
    if origin is Union or origin is types.UnionType:
        args = get_args(annotation)
        allows_none = type(None) in args
        non_none = [arg for arg in args if arg is not type(None)]
        primary = non_none[0] if len(non_none) == 1 else annotation
        return primary, allows_none
    return annotation, False


def _coerce_str_item(item: Any) -> str | None:
    if isinstance(item, str):
        stripped = item.strip()
        return stripped or None
    if isinstance(item, dict):
        parts = [v.strip() for v in item.values() if isinstance(v, str) and v.strip()]
        return ": ".join(parts) if parts else None
    if isinstance(item, (int, float, bool)):
        return str(item)
    return None


def _is_single_key_wrapper(
    sole_key: str,
    sole_value: Any,
    response_model: type[BaseModel],
) -> bool:
    if not isinstance(sole_value, dict):
        return False
    if sole_key not in response_model.model_fields:
        return True
    field_ann, _ = _unwrap_annotation(response_model.model_fields[sole_key].annotation)
    if field_ann is dict or get_origin(field_ann) is dict:
        return False
    if isinstance(field_ann, type) and issubclass(field_ann, BaseModel):
        return False
    return bool(set(sole_value) & set(response_model.model_fields))


def _normalize_payload_for_model(
    data: dict[str, Any], response_model: type[BaseModel]
) -> dict[str, Any]:
    if len(data) == 1:
        sole_key, sole_value = next(iter(data.items()))
        if _is_single_key_wrapper(sole_key, sole_value, response_model):
            data = sole_value

    normalized = dict(data)
    for name, field_info in response_model.model_fields.items():
        if name not in normalized:
            continue

        primary_ann, allows_none = _unwrap_annotation(field_info.annotation)
        value = normalized[name]

        if value is None:
            if not allows_none and not field_info.is_required():
                normalized.pop(name)
            continue

        if get_origin(primary_ann) is list and get_args(primary_ann) == (str,):
            coerced_list: list[str] | None = None
            if isinstance(value, str):
                stripped = value.strip()
                coerced_list = [stripped] if stripped else []
            elif isinstance(value, list):
                coerced_list = []
                for item in value:
                    coerced_item = _coerce_str_item(item)
                    if coerced_item is not None:
                        coerced_list.append(coerced_item)

            if coerced_list is not None:
                max_length: int | None = None
                for meta in field_info.metadata:
                    raw_max = getattr(meta, "max_length", None)
                    if isinstance(raw_max, int):
                        max_length = raw_max
                        break
                if max_length is not None:
                    coerced_list = coerced_list[:max_length]
                normalized[name] = coerced_list
            continue

        if isinstance(primary_ann, type) and issubclass(primary_ann, Enum):
            if isinstance(value, str):
                raw_lower = value.strip().lower()
                slug = raw_lower.replace(" ", "_").replace("-", "_")
                for member in primary_ann:
                    member_val = str(member.value).lower()
                    member_slug = member_val.replace(" ", "_").replace("-", "_")
                    if raw_lower == member_val or slug in {member_slug, member.name.lower()}:
                        normalized[name] = member.value
                        break
            continue

        if primary_ann is float and isinstance(value, (int, float)) and not isinstance(value, bool):
            has_ge_zero = any(getattr(meta, "ge", None) == 0 for meta in field_info.metadata)
            has_le_one = any(getattr(meta, "le", None) == 1 for meta in field_info.metadata)
            if has_ge_zero and has_le_one:
                num = float(value)
                if 1.0 < num <= 100.0:
                    num = num / 100.0
                normalized[name] = max(0.0, min(1.0, num))

    return normalized


def validate_structured_output(raw_text: str, response_model: type[T]) -> T:
    """Parse and validate model output against response_model with safe normalization fallback."""
    candidates = extract_json_candidates(raw_text)
    if not candidates:
        return response_model.model_validate_json(extract_json_payload(raw_text))

    primary_error: ValidationError | None = None
    for candidate in candidates:
        try:
            return response_model.model_validate(candidate)
        except ValidationError as exc:
            if primary_error is None:
                primary_error = exc

    for candidate in candidates:
        normalized = _normalize_payload_for_model(candidate, response_model)
        try:
            return response_model.model_validate(normalized)
        except ValidationError:
            continue

    assert primary_error is not None
    raise primary_error


def summarize_validation_errors(exc: ValidationError, *, max_items: int = 5) -> list[str]:
    """Return sanitized `loc:type` validation error summaries without echoing raw input."""
    summary: list[str] = []
    for error in exc.errors()[:max_items]:
        loc = ".".join(str(part) for part in error.get("loc", ())) or "$"
        err_type = str(error.get("type", "validation_error"))
        summary.append(f"{loc}:{err_type}")
    return summary
