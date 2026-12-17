class AIUtilityError(Exception):
    """Base application exception mapped to a consistent JSON error envelope."""

    status_code: int = 500
    detail: str = "AI processing failed"
    headers: dict[str, str] | None = None

    def __init__(
        self,
        detail: str | None = None,
        *,
        retry_after: float | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        self.detail = detail or self.__class__.detail
        self.retry_after = retry_after
        self.headers = headers if headers is not None else self.__class__.headers
        super().__init__(self.detail)


class UnauthorizedError(AIUtilityError):
    """Raised when an API key is missing or does not match a configured key."""

    status_code = 401
    detail = "Missing or invalid API key"
    headers = {"WWW-Authenticate": "Bearer"}


class InputTooLargeError(AIUtilityError):
    """Raised when the user input exceeds the configured character or byte limit."""

    status_code = 413
    detail = "Input exceeds the allowed size"


class ContentExtractionError(AIUtilityError):
    """Raised when extracting readable text from a URL or uploaded file fails."""

    status_code = 422
    detail = "Failed to extract content from the provided source"


class ModelOutputError(AIUtilityError):
    """Raised when the model returns empty or unparseable structured output."""

    status_code = 502
    detail = "Model returned an invalid response"


class RateLimitExceededError(AIUtilityError):
    """Raised when the upstream AI provider returns a 429 rate-limit error."""

    status_code = 429
    detail = "Upstream rate limit exceeded"


class QuotaExceededError(AIUtilityError):
    """Raised when a tenant exceeds per-minute request limits or token quotas."""

    status_code = 429
    detail = "Tenant rate limit or token quota exceeded"


class UpstreamAuthError(AIUtilityError):
    """Raised when upstream AI rejects credentials or permissions."""

    status_code = 502
    detail = "Upstream AI authentication failed; check OpenCode provider configuration"


class UpstreamRequestError(AIUtilityError):
    """Raised when upstream AI rejects the request payload or configured model."""

    status_code = 502
    detail = "Upstream AI rejected the request or configured model"


class UpstreamServiceError(AIUtilityError):
    """Raised when the upstream AI provider fails with a 5xx or connection error."""

    status_code = 503
    detail = "Upstream AI service temporarily unavailable"


class UpstreamTimeoutError(AIUtilityError):
    """Raised when an upstream AI request exceeds the configured timeout."""

    status_code = 504
    detail = "Upstream AI request timed out"
