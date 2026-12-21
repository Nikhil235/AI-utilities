import asyncio
import json
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ValidationError
from tenacity import AsyncRetrying, retry_if_exception_type, stop_after_attempt, wait_exponential

from app.ai_base import (
    AIResult,
    T,
    build_schema_system_prompt,
    summarize_validation_errors,
    validate_structured_output,
)
from app.exceptions import (
    AIUtilityError,
    InputTooLargeError,
    ModelOutputError,
    RateLimitExceededError,
    UpstreamAuthError,
    UpstreamServiceError,
    UpstreamTimeoutError,
)
from app.logging import get_logger

logger = get_logger(__name__)


class _RetryableOpenCodeError(Exception):
    """Internal wrapper for transient OpenCode failures eligible for retry."""

    def __init__(self, error: AIUtilityError) -> None:
        self.error = error
        super().__init__(error.detail)


def _build_structured_prompt(
    *,
    system_prompt: str,
    user_prompt: str,
    response_model: type[BaseModel],
    temperature: float,
) -> str:
    """Build a self-contained prompt instructing OpenCode to return schema-valid JSON."""
    schema_prompt = build_schema_system_prompt(
        f"{system_prompt}\n\n"
        f"Target creativity / temperature hint: {temperature}\n"
        "Do NOT call any tools, read files, write files, or run commands.",
        response_model,
    )
    return f"{schema_prompt}\n\nUser input:\n{user_prompt}"


def _extract_error_text(event: dict[str, Any]) -> str | None:
    """Extract a human-readable error message from an OpenCode error event."""
    err = event.get("error")
    if isinstance(err, dict):
        data = err.get("data")
        if isinstance(data, dict) and isinstance(data.get("message"), str):
            return str(data["message"])
        if isinstance(err.get("message"), str):
            return str(err["message"])
        return json.dumps(err)
    if isinstance(err, str) and err.strip():
        return err
    if isinstance(event.get("message"), str) and str(event["message"]).strip():
        return str(event["message"])
    part = event.get("part")
    if isinstance(part, dict) and isinstance(part.get("error"), str):
        return str(part["error"])
    return None


def _parse_opencode_ndjson(stdout_text: str) -> tuple[str, int, int, int, str | None]:
    """Parse OpenCode `--format json` NDJSON events into text, token counts, and error info."""
    text_chunks: list[str] = []
    input_tokens = 0
    output_tokens = 0
    error_message: str | None = None

    for raw_line in stdout_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(event, dict):
            continue

        event_type = event.get("type")
        part = event.get("part")

        if event_type == "text" and isinstance(part, dict):
            chunk = part.get("text")
            if isinstance(chunk, str):
                text_chunks.append(chunk)
        elif event_type == "step_finish" and isinstance(part, dict):
            tokens = part.get("tokens")
            if isinstance(tokens, dict):
                input_tokens += int(tokens.get("input", 0) or 0)
                output_count = int(tokens.get("output", 0) or 0)
                reasoning_count = int(tokens.get("reasoning", 0) or 0)
                output_tokens += output_count + reasoning_count
        elif event_type == "error":
            extracted = _extract_error_text(event)
            if extracted:
                error_message = extracted

    total_tokens = input_tokens + output_tokens
    return "".join(text_chunks), input_tokens, output_tokens, total_tokens, error_message


def _classify_error(message: str) -> AIUtilityError:
    """Map an OpenCode CLI/provider error message to a domain AIUtilityError."""
    lower = message.lower()
    if "429" in lower or "rate limit" in lower or "too many requests" in lower:
        return RateLimitExceededError()
    if (
        "401" in lower
        or "403" in lower
        or "unauthorized" in lower
        or "forbidden" in lower
        or "authentication" in lower
        or "invalid api key" in lower
    ):
        return UpstreamAuthError()
    if "408" in lower or "504" in lower or "timed out" in lower or "timeout" in lower:
        return UpstreamTimeoutError()
    return UpstreamServiceError()


class OpenCodeService:
    """Centralized wrapper invoking the local OpenCode CLI for free open-source models."""

    def __init__(
        self,
        *,
        cli_path: str,
        model: str,
        max_input_characters: int,
        standalone: bool = True,
        server_url: str | None = None,
        max_retries: int = 2,
        timeout_seconds: float = 60.0,
        retry_wait_base: float = 0.5,
    ) -> None:
        self._cli_path = cli_path
        self._model = model
        self._max_input_characters = max_input_characters
        self._standalone = standalone
        self._server_url = server_url.strip() if server_url and server_url.strip() else None
        self._max_retries = max_retries
        self._timeout_seconds = timeout_seconds
        self._retry_wait_base = retry_wait_base

    async def check_health(self) -> tuple[bool, str]:
        """Verify the configured OpenCode CLI executable exists on this host."""
        if Path(self._cli_path).is_file() or shutil.which(self._cli_path) is not None:
            return True, "ok"
        return False, "OpenCode CLI executable not found"

    def _build_command(self) -> list[str]:
        """Build the argument vector for `opencode run`."""
        args = [
            self._cli_path,
            "run",
            "--model",
            self._model,
            "--format",
            "json",
            "--archived",
        ]
        if self._server_url is not None:
            args.extend(["--server", self._server_url])
        elif self._standalone:
            args.append("--standalone")
        return args

    async def _run_once(self, prompt: str) -> tuple[str, int, int, int]:
        """Execute one `opencode run` subprocess call and parse its NDJSON output."""
        cmd = self._build_command()
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            cwd=tempfile.gettempdir(),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout_bytes, stderr_bytes = await asyncio.wait_for(
                proc.communicate(input=prompt.encode("utf-8")),
                timeout=self._timeout_seconds,
            )
        except TimeoutError as exc:
            proc.kill()
            await proc.wait()
            raise UpstreamTimeoutError() from exc

        stdout_text = stdout_bytes.decode("utf-8", errors="replace")
        stderr_text = stderr_bytes.decode("utf-8", errors="replace").strip()

        raw_text, input_tokens, output_tokens, total_tokens, event_error = (
            _parse_opencode_ndjson(stdout_text)
        )

        if event_error is not None or proc.returncode != 0:
            err_detail = (
                event_error or stderr_text or f"OpenCode exited with code {proc.returncode}"
            )
            mapped = _classify_error(err_detail)
            if isinstance(mapped, (RateLimitExceededError, UpstreamServiceError)):
                raise _RetryableOpenCodeError(mapped)
            raise mapped

        return raw_text, input_tokens, output_tokens, total_tokens

    async def structured_completion(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
        temperature: float = 0.2,
        utility: str = "unknown",
    ) -> AIResult[T]:
        """Execute a structured completion via OpenCode, validate schema, and log metadata."""
        if len(user_prompt) > self._max_input_characters:
            logger.warning(
                "ai_request_rejected",
                utility=utility,
                model=self._model,
                input_length=len(user_prompt),
                outcome="input_too_large",
            )
            raise InputTooLargeError()

        full_prompt = _build_structured_prompt(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            response_model=response_model,
            temperature=temperature,
        )
        started = time.perf_counter()
        attempts = 1 + max(0, self._max_retries)

        try:
            async for attempt in AsyncRetrying(
                stop=stop_after_attempt(attempts),
                wait=wait_exponential(multiplier=self._retry_wait_base, min=0, max=10),
                retry=retry_if_exception_type(_RetryableOpenCodeError),
                reraise=True,
            ):
                with attempt:
                    raw_text, input_tokens, output_tokens, total_tokens = await self._run_once(
                        full_prompt
                    )
        except _RetryableOpenCodeError as exc:
            latency_ms = round((time.perf_counter() - started) * 1000, 2)
            outcome = (
                "rate_limited"
                if isinstance(exc.error, RateLimitExceededError)
                else "upstream_unavailable"
            )
            logger.warning(
                "ai_request_failed",
                utility=utility,
                model=self._model,
                latency_ms=latency_ms,
                outcome=outcome,
                error_code=type(exc.error).__name__,
            )
            raise exc.error from exc
        except UpstreamTimeoutError as exc:
            latency_ms = round((time.perf_counter() - started) * 1000, 2)
            logger.warning(
                "ai_request_failed",
                utility=utility,
                model=self._model,
                latency_ms=latency_ms,
                outcome="timeout",
                error_code=type(exc).__name__,
            )
            raise
        except UpstreamAuthError as exc:
            latency_ms = round((time.perf_counter() - started) * 1000, 2)
            logger.error(
                "ai_request_failed",
                utility=utility,
                model=self._model,
                latency_ms=latency_ms,
                outcome="auth_failed",
                error_code=type(exc).__name__,
            )
            raise
        except OSError as exc:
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
        if not raw_text.strip():
            logger.error(
                "ai_request_failed",
                utility=utility,
                model=self._model,
                latency_ms=latency_ms,
                outcome="invalid_output",
                error_code="ModelOutputError",
                output_length=len(raw_text),
            )
            raise ModelOutputError("OpenCode returned empty structured output")

        try:
            parsed = validate_structured_output(raw_text, response_model)
        except ValidationError as exc:
            logger.error(
                "ai_request_failed",
                utility=utility,
                model=self._model,
                latency_ms=latency_ms,
                outcome="invalid_output",
                error_code="ModelOutputError",
                output_length=len(raw_text),
                validation_errors=summarize_validation_errors(exc),
            )
            raise ModelOutputError("OpenCode returned invalid structured output") from exc

        logger.info(
            "ai_request_completed",
            utility=utility,
            model=self._model,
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
            model=self._model,
        )
