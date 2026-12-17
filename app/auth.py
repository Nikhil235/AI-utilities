import hashlib
import hmac
import re
from dataclasses import dataclass

_TENANT_RE = re.compile(r"^[A-Za-z0-9._@-]{1,64}$")
_MIN_SECRET_LENGTH = 8


@dataclass(frozen=True)
class ApiKeyEntry:
    """A validated API key bound to a tenant identifier."""

    tenant_id: str
    secret: str


def derive_tenant_id(secret: str) -> str:
    """Derive a stable, non-reversible tenant identifier from a bare API key."""
    digest = hashlib.sha256(secret.encode("utf-8")).hexdigest()[:12]
    return f"key-{digest}"


def parse_api_keys(raw: str | None) -> tuple[ApiKeyEntry, ...]:
    """Parse comma/newline-separated keys formatted as `tenant:secret` or bare `secret`.

    Raises ValueError for short secrets, malformed tenants, or duplicate secrets so that
    configuration mistakes fail fast at startup.
    """
    if raw is None or not raw.strip():
        return ()

    entries: list[ApiKeyEntry] = []
    seen_secrets: set[str] = set()
    for item in re.split(r"[,\n]", raw):
        value = item.strip()
        if not value:
            continue
        if ":" in value:
            tenant, secret = (part.strip() for part in value.split(":", 1))
        else:
            tenant, secret = "", value

        if len(secret) < _MIN_SECRET_LENGTH:
            raise ValueError(
                f"API key secret must be at least {_MIN_SECRET_LENGTH} characters long"
            )
        if secret in seen_secrets:
            raise ValueError("Duplicate API key secret configured")
        if not tenant:
            tenant = derive_tenant_id(secret)
        if not _TENANT_RE.match(tenant):
            raise ValueError(
                "API key tenant must be 1-64 characters of letters, digits, '.', '_', '@', '-'"
            )

        seen_secrets.add(secret)
        entries.append(ApiKeyEntry(tenant_id=tenant, secret=secret))
    return tuple(entries)


def resolve_tenant_id(entries: tuple[ApiKeyEntry, ...], secret: str) -> str | None:
    """Return the tenant bound to a matching API key using constant-time comparison."""
    candidate_digest = hashlib.sha256(secret.encode("utf-8")).digest()
    matched: str | None = None
    for entry in entries:
        entry_digest = hashlib.sha256(entry.secret.encode("utf-8")).digest()
        if hmac.compare_digest(candidate_digest, entry_digest):
            matched = entry.tenant_id
    return matched
