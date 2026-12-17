# AI Utilities

A FastAPI service and web workbench exposing five structured AI utilities with Pydantic
validation, API key authentication, per-tenant rate limits and token quotas, token
accounting, Prometheus metrics, and structured JSON logging.

## Endpoints

| Route | Auth | Purpose |
|---|---|---|
| `GET /` | – | Interactive web workbench UI |
| `GET /docs` | – | OpenAPI / Swagger UI (hidden in production unless `EXPOSE_DOCS=true`) |
| `GET /health` | – | Liveness check |
| `GET /ready` | – | Readiness check (provider probe + usage backend, cached ~15s) |
| `GET /metrics` | – | Prometheus text metrics |
| `GET /v1/usage` | key¹ | Tenant usage snapshot, remaining quota, and limits |
| `POST /v1/summarize` | key¹ | Summaries from text, YouTube, arXiv, blog, or PDF URLs |
| `POST /v1/summarize/file` | key¹ | Summarize an uploaded PDF (`MAX_UPLOAD_BYTES` cap) |
| `POST /v1/translate` | key¹ | Terminology-controlled translation with glossary and notes |
| `POST /v1/tone` | key¹ | Tone rewriting preserving facts, with change summary |
| `POST /v1/tickets/route` | key¹ | Ticket classification, priority, escalation, and draft reply |
| `POST /v1/code/assist` | key¹ | Code generation, explanation, debugging, and improvement |

¹ Required when `API_KEYS` is configured. Send `Authorization: Bearer <key>` or `X-API-Key: <key>`.
`/v1/usage` does not consume rate-limit or quota capacity.

### Example

```bash
curl -X POST http://127.0.0.1:8000/v1/summarize \
  -H "Authorization: Bearer $API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"text": "Q3 latency dropped 34% after moving to async workers...", "style": "brief"}'
```

Successful AI responses use one envelope:

```json
{
  "result": { "...": "typed utility output" },
  "usage": {
    "input_tokens": 120,
    "output_tokens": 45,
    "total_tokens": 165,
    "model": "openrouter/free"
  }
}
```

Every error (401, 404, 405, 413, 422, 429, 500, 502, 503, 504) uses:

```json
{
  "error": {
    "code": "RequestValidationError",
    "message": "Request validation failed",
    "details": [
      {"location": "body.text", "message": "String should have at least 1 character", "type": "string_too_short"}
    ]
  }
}
```

`Retry-After` is included on rate-limit responses and `WWW-Authenticate: Bearer` on 401s.
All responses carry an `X-Request-ID` header (echoing a caller-supplied one when present).

## Authentication & Tenancy

Configure `API_KEYS` as comma-separated entries:

- `tenant:secret` binds requests from that secret to the named tenant.
- Bare `secret` entries derive a stable tenant ID (`key-<sha256 prefix>`).
- Secrets must be at least 8 characters; duplicates and invalid tenant names fail at startup.

When `API_KEYS` is set, the client-supplied `X-Tenant-ID` header is ignored and each key
gets its own rate-limit and token-quota bucket. When no keys are configured (local
development only), the sanitized `X-Tenant-ID` header or client IP is used instead.
Starting with `ENVIRONMENT=production` and no `API_KEYS` is rejected at startup.

## Providers (`AI_PROVIDER=auto`)

- **OpenRouter (Cloud / Vercel):** Selected automatically when a real `OPENROUTER_API_KEY`
  is set or `VERCEL` is present. Uses `https://openrouter.ai/api/v1/chat/completions`
  (defaults to `openrouter/free`, or any `:free` model). `/ready` probes the `/key` endpoint.
- **OpenCode CLI (Local):** Used locally when no OpenRouter key is configured (defaults to
  `opencode/deepseek-v4.1-flash-free`). `/ready` verifies the CLI executable is present.

Both providers implement the `AIService` protocol with retries, strict Pydantic output
validation, token accounting, and metadata-only logging (prompts and outputs are never logged).

## Rate Limits & Quotas

Every `/v1/*` AI request consumes one request slot per tenant per minute
(`RATE_LIMIT_REQUESTS_PER_MINUTE`) and accumulates token usage against
`TENANT_TOKEN_QUOTA`. `GET /v1/usage` shows remaining tokens and limits.

- **Default (in-memory):** sliding-window counters per process. Suitable for local use and
  single-instance Docker; resets on restart and is not shared between workers or
  serverless instances.
- **Shared (Redis REST):** set both `UPSTASH_REDIS_REST_URL` and
  `UPSTASH_REDIS_REST_TOKEN` (Upstash Redis or Vercel KV). Limits and usage are then
  stored via the REST pipeline API and shared across instances. If Redis is temporarily
  unreachable, enforcement falls back to in-memory limits and logs `usage_backend_failed`.

## Configuration

All settings are environment variables (see `.env.example`).

| Variable | Default | Notes |
|---|---|---|
| `AI_PROVIDER` | `auto` | `auto`, `openrouter`, or `opencode` |
| `OPENROUTER_API_KEY` | – | Required for OpenRouter / Vercel |
| `OPENROUTER_MODEL` | `openrouter/free` | Any OpenRouter model ID |
| `OPENROUTER_MAX_RETRIES` | `1` | Retries after the first attempt |
| `OPENROUTER_TIMEOUT_SECONDS` | `25` | Per-attempt timeout; fits Vercel's 60s limit |
| `OPENCODE_MODEL` | `opencode/deepseek-v4.1-flash-free` | Local CLI model |
| `OPENCODE_CLI_PATH` | auto-detected | Override CLI executable path |
| `OPENCODE_MAX_RETRIES` | `2` | Retries after the first attempt |
| `OPENCODE_TIMEOUT_SECONDS` | `60` | Per-attempt subprocess timeout |
| `API_KEYS` | – | `tenant:secret,...` entries enabling auth on `/v1/*` |
| `UPSTASH_REDIS_REST_URL` | – | Shared usage store URL (with token) |
| `UPSTASH_REDIS_REST_TOKEN` | – | Shared usage store token |
| `SUPADATA_API_KEY` | – | Optional cloud YouTube transcript fallback |
| `YOUTUBE_PROXY_URL` | – | Optional proxy for YouTube transcripts |
| `MAX_INPUT_CHARACTERS` | `100000` | Prompt character budget |
| `MAX_UPLOAD_BYTES` | `10485760` | Uploaded PDF cap (10 MiB) |
| `MAX_DOWNLOAD_BYTES` | `10485760` | Remote URL fetch cap (10 MiB) |
| `EXTRACTOR_TIMEOUT_SECONDS` | `15` | URL fetch timeout during extraction |
| `RATE_LIMIT_REQUESTS_PER_MINUTE` | `60` | Per-tenant request budget |
| `TENANT_TOKEN_QUOTA` | `1000000` | Cumulative per-tenant token quota |
| `ENVIRONMENT` | `development` | `production` enables startup guard + docs gating |
| `EXPOSE_DOCS` | `false` | Allow `/docs` in production when `true` |
| `LOG_LEVEL` | `INFO` | Root log level (JSON logs to stdout) |

## Local Setup

```bash
cp .env.example .env
uv sync --extra dev
uv run uvicorn app.main:app --env-file .env --host 127.0.0.1 --port 8000
```

Open <http://127.0.0.1:8000/> for the workbench. If `API_KEYS` is set, enter a key in the
top-bar **API Key** field (kept in `sessionStorage`, sent as `Authorization: Bearer`).

## Quality Checks

```bash
uv lock --check
uv run ruff check app tests
uv run mypy app tests
uv run pytest -v --cov=app --cov-report=term-missing --cov-fail-under=80
```

CI runs these on Python 3.11 and 3.12, audits dependencies with `pip-audit`, and builds
the Docker image. Optional git hooks: `uvx pre-commit install`.

## Docker

```bash
cp .env.example .env
docker compose up --build
```

The image installs dependencies from `uv.lock`, runs as a non-root user, and defines a
`/health` healthcheck.

## Vercel Deployment

`vercel.json` configures `app/main.py` with `maxDuration: 60`. Default OpenRouter timeout
and retry settings are sized to stay within that budget
(`(1 + 1 attempt) × 25s + backoff`). If you raise retries or timeouts, raise `maxDuration`
accordingly (available plan limits apply).

1. Push this repository to GitHub and import it in Vercel (or run `vercel --prod`).
2. Environment variables to set in Vercel:
   - `OPENROUTER_API_KEY` (required), optionally `OPENROUTER_MODEL=openrouter/free`
   - `API_KEYS` (strongly recommended; required if `ENVIRONMENT=production`)
   - `ENVIRONMENT=production`
   - `UPSTASH_REDIS_REST_URL` + `UPSTASH_REDIS_REST_TOKEN` for shared rate limits
   - `SUPADATA_API_KEY` if summarizing YouTube videos from cloud IPs
3. Deploy. Never commit `.env`.

Expose `/metrics` only to your monitoring if the deployment is public (e.g., via Vercel
firewall rules or a reverse proxy).

## Project Layout

```text
app/
  main.py              FastAPI app, lifespan, middleware, error handlers, ops endpoints
  config.py            Pydantic settings and startup validation
  auth.py              API key parsing and constant-time tenant resolution
  dependencies.py      FastAPI dependencies (auth tenant, tracker, services)
  usage.py             Async usage tracker: Redis REST backend + in-memory fallback
  metrics.py           In-process Prometheus counters and histograms
  ai_base.py           AIService protocol, AIResult, JSON extraction helpers
  openrouter_client.py OpenRouter chat-completions provider
  opencode_client.py   Local OpenCode CLI provider
  extractors.py        Text/URL/YouTube/arXiv/PDF extraction with SSRF guard
  services/            One service per AI utility (prompts, schemas, post-processing)
  routers/             HTTP routes for each utility plus /v1/usage
  schemas/             Request/response Pydantic models and error envelopes
  prompts/             System prompts for each utility
  static/              Web workbench (index.html, app.js)
tests/                 Unit, API integration, resilience, and UI consistency tests
```

## Security

See [SECURITY.md](SECURITY.md) for the security model, reporting process, and production
hardening checklist.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Changes are tracked in [CHANGELOG.md](CHANGELOG.md).

## License

[MIT](LICENSE) © 2026 Nikhil Arjun
