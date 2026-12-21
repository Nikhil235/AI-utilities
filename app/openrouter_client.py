import time
from typing import Any, Literal

import httpx
from pydantic import BaseModel, ValidationError
from tenacity import AsyncRetrying, RetryCallState, retry_if_exception_type, stop_after_attempt
from tenacity.wait import wait_base

from app.ai_base import (
    AIResult,
    T,
    build_schema_system_prompt,
    build_strict_json_schema,
    summarize_validation_errors,
    validate_structured_output,
)
from app.exceptions import (
    InputTooLargeError,
    ModelOutputError,
    RateLimitExceededError,
    UpstreamAuthError,
    UpstreamRequestError,
    UpstreamServiceError,
    UpstreamTimeoutError,
)
from app.logging import get_logger

logger = get_logger(__name__)

_ResponseFormatMode = Literal["json_schema", "json_object", "none"]
_SCHEMA_FALLBACK_KEYWORDS = (
    "response_format",
    "json_schema",
    "structured",
    "schema",
    "endpoint",
    "provider",
)
_JSON_OBJECT_FALLBACK_KEYWORDS = (
    "response_format",
    "json_object",
    "structured",
    "endpoint",
    "provider",
)


class _RetryableHTTPError(Exception):
    """Internal wrapper for retryable OpenRouter HTTP responses."""

    def __init__(self, response: httpx.Response) -> None:
        self.response = response
        super().__init__(f"HTTP {response.status_code}")


class _NonRetryableHTTPError(Exception):
    """Internal wrapper for non-retryable OpenRouter HTTP responses."""

    def __init__(self, response: httpx.Response) -> None:
        self.response = response
        super().__init__(f"HTTP {response.status_code}")


def _parse_retry_after(response: httpx.Response) -> float | None:
    """Extract numeric Retry-After header seconds from an HTTP response if present."""
    raw_value = response.headers.get("retry-after") or response.headers.get("Retry-After")
    if raw_value is None:
        return None
    try:
        parsed = float(raw_value)
    except (TypeError, ValueError):
        return None
    return max(0.0, parsed)


class _RetryAfterOrExponentialWait(wait_base):
    """Wait strategy honoring Retry-After headers when present, else exponential backoff."""

    def __init__(self, base_wait: float) -> None:
        self._base_wait = base_wait

    def __call__(self, retry_state: RetryCallState) -> float:
        outcome = retry_state.outcome
        if outcome is not None and outcome.failed:
            exc = outcome.exception()
            if isinstance(exc, _RetryableHTTPError):
                retry_after = _parse_retry_after(exc.response)
                if retry_after is not None:
                    return retry_after
        exponent = max(0, retry_state.attempt_number - 1)
        return float(self._base_wait * (2**exponent))


def _extract_message_text(payload: dict[str, Any]) -> str:
    """Extract assistant text content from an OpenAI-compatible Chat Completions response."""
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        return ""
    first = choices[0]
    if not isinstance(first, dict):
        return ""
    message = first.get("message")
    if not isinstance(message, dict):
        return ""
    extracted = ""
    content = message.get("content")
    if isinstance(content, str):
        extracted = content
    elif isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        extracted = "".join(parts)

    if extracted.strip():
        return extracted

    for key in ("reasoning", "reasoning_content"):
        fallback = message.get(key)
        if isinstance(fallback, str) and fallback.strip():
            return fallback
    return extracted


def _extract_finish_reason(payload: dict[str, Any]) -> str | None:
    """Extract choices[0].finish_reason if present."""
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        return None
    first = choices[0]
    if not isinstance(first, dict):
        return None
    reason = first.get("finish_reason")
    return str(reason) if reason is not None else None


class OpenRouterService:
    """Centralized wrapper for OpenRouter's OpenAI-compatible Chat Completions API."""

    def __init__(
        self,
        client: httpx.AsyncClient,
        *,
        api_key: str,
        model: str = "openrouter/free",
        base_url: str = "https://openrouter.ai/api/v1",
        site_url: str = "http://localhost:8000",
        app_name: str = "AI Utilities",
        max_input_characters: int = 100_000,
        max_retries: int = 2,
        retry_wait_base: float = 0.5,
    ) -> None:
        self._client = client
        self._api_key = api_key
        self._model = model
        self._base_url = base_url.rstrip("/")
        self._endpoint = f"{self._base_url}/chat/completions"
        self._site_url = site_url
        self._app_name = app_name
        self._max_input_characters = max_input_characters
        self._max_retries = max_retries
        self._retry_wait_base = retry_wait_base

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": self._site_url,
            "X-Title": self._app_name,
        }

    async def check_health(self) -> tuple[bool, str]:
        """Probe OpenRouter's key endpoint to verify credentials and reachability."""
        try:
            response = await self._client.get(
                f"{self._base_url}/key",
                headers={"Authorization": f"Bearer {self._api_key}"},
                timeout=5.0,
            )
        except httpx.HTTPError as exc:
            return False, f"OpenRouter unreachable ({type(exc).__name__})"
        if response.status_code == 200:
            return True, "ok"
        if response.status_code in {401, 403}:
            return False, "OpenRouter authentication failed"
        return False, f"OpenRouter returned HTTP {response.status_code}"

    def _build_payload(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[BaseModel],
        temperature: float,
        response_format_mode: _ResponseFormatMode,
        extra_system_note: str | None = None,
    ) -> dict[str, Any]:
        system_content = build_schema_system_prompt(system_prompt, response_model)
        if extra_system_note:
            system_content = f"{system_content}\n\n{extra_system_note}"
        payload: dict[str, Any] = {
            "model": self._model,
            "messages": [
                {"role": "system", "content": system_content},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
        }
        if response_format_mode == "json_schema":
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": response_model.__name__,
                    "strict": True,
                    "schema": build_strict_json_schema(response_model),
                },
            }
        elif response_format_mode == "json_object":
            payload["response_format"] = {"type": "json_object"}
        return payload

    def _next_response_format_mode(
        self,
        current_mode: _ResponseFormatMode,
        status_code: int,
        body_lower: str,
    ) -> _ResponseFormatMode | None:
        if status_code not in {400, 404}:
            return None
        if current_mode == "json_schema":
            if "json_object" in body_lower and "json_schema" not in body_lower:
                return "none"
            if status_code == 404 or any(
                keyword in body_lower for keyword in _SCHEMA_FALLBACK_KEYWORDS
            ):
                return "json_object"
            return None
        if current_mode == "json_object":
            if status_code == 404 or any(
                keyword in body_lower for keyword in _JSON_OBJECT_FALLBACK_KEYWORDS
            ):
                return "none"
        return None

    async def _post_once(self, payload: dict[str, Any]) -> httpx.Response:
        response = await self._client.post(
            self._endpoint,
            headers=self._headers(),
            json=payload,
        )
        if response.status_code >= 400:
            if response.status_code in {408, 429} or response.status_code >= 500:
                raise _RetryableHTTPError(response)
            raise _NonRetryableHTTPError(response)
        return response

    async def _send_with_retries(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[BaseModel],
        temperature: float,
        response_format_mode: _ResponseFormatMode,
        extra_system_note: str | None,
        attempts: int,
        started: float,
        utility: str,
    ) -> tuple[httpx.Response, _ResponseFormatMode]:
        mode = response_format_mode
        try:
            while True:
                payload = self._build_payload(
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    response_model=response_model,
                    temperature=temperature,
                    response_format_mode=mode,
                    extra_system_note=extra_system_note,
                )
                try:
                    async for attempt in AsyncRetrying(
                        stop=stop_after_attempt(attempts),
                        wait=_RetryAfterOrExponentialWait(self._retry_wait_base),
                        retry=retry_if_exception_type(
                            (_RetryableHTTPError, httpx.ConnectError, httpx.RemoteProtocolError)
                        ),
                        reraise=True,
                    ):
                        with attempt:
                            response = await self._post_once(payload)
                    return response, mode
                except _NonRetryableHTTPError as exc:
                    next_mode = self._next_response_format_mode(
                        mode,
                        exc.response.status_code,
                        exc.response.text.lower(),
                    )
                    if next_mode is not None:
                        mode = next_mode
                        continue
                    raise
        except httpx.TimeoutException as exc:
            latency_ms = round((time.perf_counter() - started) * 1000, 2)
            logger.warning(
                "ai_request_failed",
                utility=utility,
                model=self._model,
                latency_ms=latency_ms,
                outcome="timeout",
                error_code=type(exc).__name__,
            )
            raise UpstreamTimeoutError() from exc
        except _RetryableHTTPError as exc:
            latency_ms = round((time.perf_counter() - started) * 1000, 2)
            status = exc.response.status_code
            retry_after = _parse_retry_after(exc.response)
            if status == 429:
                logger.warning(
                    "ai_request_failed",
                    utility=utility,
                    model=self._model,
                    latency_ms=latency_ms,
                    outcome="rate_limited",
                    error_code="HTTP429",
                )
                raise RateLimitExceededError(retry_after=retry_after) from exc
            if status in {408, 504}:
                logger.warning(
                    "ai_request_failed",
                    utility=utility,
                    model=self._model,
                    latency_ms=latency_ms,
                    outcome="timeout",
                    error_code=f"HTTP{status}",
                )
                raise UpstreamTimeoutError() from exc
            logger.error(
                "ai_request_failed",
                utility=utility,
                model=self._model,
                latency_ms=latency_ms,
                outcome="upstream_unavailable",
                error_code=f"HTTP{status}",
            )
            raise UpstreamServiceError(retry_after=retry_after) from exc
        except _NonRetryableHTTPError as exc:
            latency_ms = round((time.perf_counter() - started) * 1000, 2)
            status = exc.response.status_code
            if status in {401, 403}:
                logger.error(
                    "ai_request_failed",
                    utility=utility,
                    model=self._model,
                    latency_ms=latency_ms,
                    outcome="auth_failed",
                    error_code=f"HTTP{status}",
                )
                raise UpstreamAuthError(
                    "Upstream AI authentication failed; check OPENROUTER_API_KEY"
                ) from exc
            logger.error(
                "ai_request_failed",
                utility=utility,
                model=self._model,
                latency_ms=latency_ms,
                outcome="bad_request",
                error_code=f"HTTP{status}",
            )
            raise UpstreamRequestError() from exc
        except httpx.HTTPError as exc:
            latency_ms = round((time.perf_counter() - started) * 1000, 2)
            logger.error(
                "ai_request_failed",
                utility=utility,
                model=self._model,
                latency_ms=latency_ms,
                outcome="upstream_unavailable",
                error_code=type(exc).__name__,
            )
            raise UpstreamServiceError() from exc

    async def structured_completion(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
        temperature: float = 0.2,
        utility: str = "unknown",
    ) -> AIResult[T]:
        """Execute a structured OpenRouter completion, validate JSON, and log metadata."""
        if len(user_prompt) > self._max_input_characters:
            logger.warning(
                "ai_request_rejected",
                utility=utility,
                model=self._model,
                input_length=len(user_prompt),
                outcome="input_too_large",
            )
            raise InputTooLargeError()

        started = time.perf_counter()
        attempts = 1 + max(0, self._max_retries)
        output_attempts = 1 + max(0, self._max_retries)
        response_format_mode: _ResponseFormatMode = "json_schema"
        attempt_temperature = temperature
        extra_system_note: str | None = None

        for output_attempt in range(1, output_attempts + 1):
            response, response_format_mode = await self._send_with_retries(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                response_model=response_model,
                temperature=attempt_temperature,
                response_format_mode=response_format_mode,
                extra_system_note=extra_system_note,
                attempts=attempts,
                started=started,
                utility=utility,
            )

            latency_ms = round((time.perf_counter() - started) * 1000, 2)
            resolved_model = self._model
            finish_reason: str | None = None
            output_length = len(response.text)
            validation_errors: list[str]
            error_message: str
            cause: Exception | None = None

            try:
                body = response.json()
            except ValueError as exc:
                validation_errors = ["non_json_response"]
                error_message = "OpenRouter returned non-JSON response"
                cause = exc
            else:
                if not isinstance(body, dict):
                    validation_errors = ["invalid_payload"]
                    error_message = "OpenRouter returned invalid response payload"
                else:
                    resolved_model = str(body.get("model") or self._model)
                    raw_text = _extract_message_text(body)
                    finish_reason = _extract_finish_reason(body)
                    output_length = len(raw_text)
                    if not raw_text.strip():
                        validation_errors = ["empty_output"]
                        error_message = "OpenRouter returned empty structured output"
                    else:
                        try:
                            parsed = validate_structured_output(raw_text, response_model)
                        except ValidationError as exc:
                            validation_errors = summarize_validation_errors(exc)
                            error_message = "OpenRouter returned invalid structured output"
                            cause = exc
                        else:
                            usage_obj = body.get("usage")
                            usage_dict = usage_obj if isinstance(usage_obj, dict) else {}
                            input_tokens = int(usage_dict.get("prompt_tokens", 0) or 0)
                            output_tokens = int(usage_dict.get("completion_tokens", 0) or 0)
                            total_tokens = int(
                                usage_dict.get("total_tokens") or (input_tokens + output_tokens)
                            )

                            logger.info(
                                "ai_request_completed",
                                utility=utility,
                                model=resolved_model,
                                latency_ms=latency_ms,
                                input_tokens=input_tokens,
                                output_tokens=output_tokens,
                                total_tokens=total_tokens,
                                outcome="success",
                            )

                            return AIResult(
                                data=parsed,
                                input_tokens=input_tokens,
                                output_tokens=output_tokens,
                                total_tokens=total_tokens,
                                model=resolved_model,
                            )

            if output_attempt < output_attempts:
                logger.warning(
                    "ai_output_retry",
                    utility=utility,
                    model=resolved_model,
                    attempt=output_attempt,
                    finish_reason=finish_reason,
                    output_length=output_length,
                    validation_errors=validation_errors,
                )
                attempt_temperature = 0.0
                joined_errors = ", ".join(validation_errors)
                extra_system_note = (
                    f"Previous output failed JSON schema validation ({joined_errors}). "
                    "Respond ONLY with a single complete, valid raw JSON object matching "
                    "the schema."
                )
                continue

            logger.error(
                "ai_request_failed",
                utility=utility,
                model=resolved_model,
                latency_ms=latency_ms,
                outcome="invalid_output",
                error_code="ModelOutputError",
                finish_reason=finish_reason,
                output_length=output_length,
                validation_errors=validation_errors,
            )
            if cause is not None:
                raise ModelOutputError(error_message) from cause
            raise ModelOutputError(error_message)

        raise ModelOutputError("OpenRouter returned invalid structured output")
