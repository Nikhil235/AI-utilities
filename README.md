# AI Utilities

A FastAPI service and web workbench exposing five structured AI utilities with Pydantic validation, token accounting, per-tenant rate/quota controls, and structured JSON logging.

## Endpoints & UI

| Route | Purpose |
|---|---|
| `GET /` | Interactive web workbench UI |
| `GET /docs` | OpenAPI / Swagger UI |
| `GET /health` | Liveness check |
| `GET /ready` | Readiness check (`provider`, `model`, `environment`) |
| `POST /v1/summarize` | Brief, detailed, or executive summaries with key points & action items |
| `POST /v1/translate` | Terminology-controlled translation with glossary and uncertainty notes |
| `POST /v1/tone` | Tone rewriting preserving facts and summarizing changes |
| `POST /v1/tickets/route` | Support ticket classification, priority, escalation, and draft reply |
| `POST /v1/code/assist` | Code generation, explanation, debugging, and improvement |

## Providers (`AI_PROVIDER=auto`)

- **OpenRouter (Cloud / Vercel):** Automatically selected when `OPENROUTER_API_KEY` is set or `VERCEL` is present. Uses `https://openrouter.ai/api/v1/chat/completions` (defaults to `openrouter/free`, or any `:free` model).
- **OpenCode CLI (Local):** Used locally when no `OPENROUTER_API_KEY` is configured (defaults to `opencode/deepseek-v4.1-flash-free`).

## Local Setup

```bash
cp .env.example .env
uv sync --extra dev
uv run uvicorn app.main:app --env-file .env --host 127.0.0.1 --port 8000
```

## Quality Checks

```bash
uv run ruff check app tests
uv run mypy app tests
uv run pytest -v
```

## Docker

```bash
cp .env.example .env
docker compose up --build
```

## Vercel Deployment

`vercel.json` configures `app/main.py` as the FastAPI Fluid Compute entrypoint.

1. Push this repository to GitHub and import it in Vercel (or run `vercel --prod` with the Vercel CLI).
2. Add `OPENROUTER_API_KEY` (and optionally `OPENROUTER_MODEL=openrouter/free`) under **Settings → Environment Variables**.
3. Deploy. Never commit `.env`.
