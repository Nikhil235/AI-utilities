# Contributing

Thanks for helping improve AI Utilities.

## Development Setup

```bash
cp .env.example .env
uv sync --extra dev
uv run uvicorn app.main:app --env-file .env --host 127.0.0.1 --port 8000
```

The service defaults to the local OpenCode CLI provider when no `OPENROUTER_API_KEY`
is configured. For cloud-like testing, set `OPENROUTER_API_KEY` or `AI_PROVIDER=openrouter`.

## Before Opening a Pull Request

Run the same checks as CI:

```bash
uv lock --check
uv run ruff check app tests
uv run mypy app tests
uv run pytest -v --cov=app --cov-report=term-missing --cov-fail-under=80
```

Optional: install the git hooks with `uvx pre-commit install`.

## Guidelines

- Keep the layering intact: routers → services → `AIService` protocol → provider clients.
  Business logic belongs in `app/services/`, not in routers.
- All provider calls must go through `AIService.structured_completion` so retries,
  validation, token accounting, and logging stay consistent.
- Add or update tests under `tests/` for every behavior change. Provider HTTP calls
  should be tested with `httpx.MockTransport` and never hit the network.
- Never log prompts, completions, API keys, or other customer content.
- Return errors via `AIUtilityError` subclasses (or the framework handlers in
  `app/main.py`) so clients always receive the `{"error": {"code", "message"}}` envelope.
- Update `README.md`, `.env.example`, and `CHANGELOG.md` when adding settings, endpoints,
  or user-visible behavior.
- Keep `pyproject.toml` version, `app/main.py` version, and `CHANGELOG.md` in sync.

## Commit Messages

Use conventional prefixes such as `feat:`, `fix:`, `docs:`, `test:`, `refactor:`, `chore:`.
