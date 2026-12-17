# Changelog

All notable changes to this project are documented in this file.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and
[Semantic Versioning](https://semver.org/).

## [1.1.0] - 2026-12-17

### Added

- API key authentication via `API_KEYS` (`tenant:secret` or bare secrets) with
  `Authorization: Bearer` and `X-API-Key` support, constant-time key verification,
  tenant binding, and a startup guard for `ENVIRONMENT=production`.
- Optional Redis REST (Upstash / Vercel KV) backend for shared rate limits and token
  quotas via `UPSTASH_REDIS_REST_URL` / `UPSTASH_REDIS_REST_TOKEN`, with automatic
  in-memory fallback during outages.
- `GET /v1/usage` endpoint exposing per-tenant usage, remaining quota, and limits.
- `GET /metrics` Prometheus text endpoint (HTTP counters/histograms and AI token usage).
- Provider health checks in `GET /ready` for OpenRouter (`/key` probe) and OpenCode CLI,
  cached briefly to avoid probe amplification.
- Upload/download size caps (`MAX_UPLOAD_BYTES`, `MAX_DOWNLOAD_BYTES`), extractor
  timeout setting (`EXTRACTOR_TIMEOUT_SECONDS`), and early `Content-Length` rejection
  for oversized uploads.
- Security headers (CSP, `X-Content-Type-Options`, `X-Frame-Options`, `Referrer-Policy`,
  `Permissions-Policy`) and production docs gating (`EXPOSE_DOCS`).
- API key field in the web workbench (sent as `Authorization: Bearer`, kept in
  `sessionStorage` only).
- Consistent `{"error": {"code", "message", "details?"}}` envelopes for validation
  errors (422), HTTP errors (404/405), auth failures (401), and unhandled exceptions (500).
- Community and repository files: `LICENSE`, `SECURITY.md`, `CONTRIBUTING.md`,
  `CHANGELOG.md`, `.dockerignore`, `.pre-commit-config.yaml`, Dependabot config.
- CI now tests Python 3.11 and 3.12, verifies the lockfile, enforces coverage (80%),
  audits dependencies, and builds the Docker image.

### Changed

- `UsageTracker` is now async with a pluggable backend and bounded in-memory windows.
- Default OpenRouter timeout/retry budget reduced to 25s × (1 retry) so requests fit
  inside the 60s Vercel function limit.
- Docker image builds from `uv.lock`, runs as a non-root user, and includes a healthcheck.
- Bumped package/API version from `0.1.0` / `1.0.0` mismatch to `1.1.0`.
- Reworked README with auth, configuration, endpoints, deployment, and architecture docs.

### Fixed

- Unhandled exceptions previously bypassed logging/metrics and returned FastAPI's
  default 500 body; they now return a safe JSON envelope with a request ID.
- `X-Tenant-ID` is sanitized and length-limited and is ignored when API keys are enabled.
- Rate-limit window entries are evicted when empty instead of accumulating per tenant.

## [1.0.0] - 2026-12-16

### Added

- Initial FastAPI AI utilities service with summarize (text, URLs, YouTube, arXiv,
  PDFs), translate, tone control, ticket routing, and code assistant endpoints.
- OpenRouter cloud provider and OpenCode CLI local provider with retries and
  structured JSON validation.
- Web workbench UI, Docker support, and Vercel deployment configuration.
