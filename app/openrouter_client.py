import time
from typing import Any

import httpx
from pydantic import BaseModel, ValidationError
from tenacity import AsyncRetrying, RetryCallState, retry_if_exception_type, stop_after_attempt
from tenacity.wait import wait_base

from app.ai_base import AIResult, T, build_schema_system_prompt, extract_json_payload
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
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return "".join(parts)
    return ""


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
        include_response_format: bool,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self._model,
            "messages": [
                {
                    "role": "system",
                    "content": build_schema_system_prompt(system_prompt, response_model),
                },
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
        }
        if include_response_format:
            payload["response_format"] = {"type": "json_object"}
        return payload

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
        include_response_format = True

        try:
            while True:
                payload = self._build_payload(
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    response_model=response_model,
                    temperature=temperature,
                    include_response_format=include_response_format,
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
                    break
                except _NonRetryableHTTPError as exc:
                    body_lower = exc.response.text.lower()
                    if (
                        exc.response.status_code == 400
                        and include_response_format
                        and ("response_format" in body_lower or "json_object" in body_lower)
                    ):
                        include_response_format = False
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

        latency_ms = round((time.perf_counter() - started) * 1000, 2)
        try:
            body = response.json()
        except ValueError as exc:
            raise ModelOutputError("OpenRouter returned non-JSON response") from exc

        if not isinstance(body, dict):
            raise ModelOutputError("OpenRouter returned invalid response payload")

        resolved_model = str(body.get("model") or self._model)
        raw_text = _extract_message_text(body)
        json_payload = extract_json_payload(raw_text)
        if not json_payload.strip():
            logger.error(
                "ai_request_failed",
                utility=utility,
                model=resolved_model,
                latency_ms=latency_ms,
                outcome="invalid_output",
                error_code="ModelOutputError",
            )
            raise ModelOutputError("OpenRouter returned empty structured output")

        try:
            parsed = response_model.model_validate_json(json_payload)
        except ValidationError as exc:
            logger.error(
                "ai_request_failed",
                utility=utility,
                model=resolved_model,
                latency_ms=latency_ms,
                outcome="invalid_output",
                error_code="ModelOutputError",
            )
            raise ModelOutputError("OpenRouter returned invalid structured output") from exc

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
