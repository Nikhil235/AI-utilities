# Security Policy

## Supported Versions

| Version | Supported          |
| ------- | ------------------ |
| 1.1.x   | :white_check_mark: |
| < 1.1   | :x:                |

## Reporting a Vulnerability

Please do **not** open a public issue for security problems. Report them privately
through GitHub's [Security Advisories](https://github.com/Nikhil235/AI-utilities/security/advisories/new)
or by emailing the maintainer listed on the GitHub profile. Include reproduction
steps, affected endpoints, and any relevant request/response details. You can expect
an initial response within 72 hours.

## Security Model

- **API keys:** Set `API_KEYS` to require `Authorization: Bearer <key>` or `X-API-Key`
  on `/v1/*` endpoints. Tenants are bound to keys; the `X-Tenant-ID` header is ignored
  when authentication is enabled. Starting with `ENVIRONMENT=production` and no
  `API_KEYS` is rejected at startup.
- **Rate limits and quotas:** Enforced per tenant. Configure
  `UPSTASH_REDIS_REST_URL` + `UPSTASH_REDIS_REST_TOKEN` (Upstash / Vercel KV) so limits
  are shared across serverless instances; otherwise enforcement is process-local and
  resets on restart.
- **Input limits:** Uploaded PDFs are capped by `MAX_UPLOAD_BYTES`, remote downloads by
  `MAX_DOWNLOAD_BYTES`, and prompt text by `MAX_INPUT_CHARACTERS`.
- **SSRF guard:** Outbound URL extraction rejects non-HTTP(S) schemes, localhost,
  link-local/metadata addresses, and private network ranges, including redirects.
  Note that DNS rebinding is not fully mitigated because validation happens before
  the HTTP request resolves the host again.
- **Secrets:** `.env` is gitignored and `.dockerignore` excludes it from images.
  Logs record metadata only (request IDs, model, latency, token counts); prompts,
  model output, and API keys are never logged.
- **Production defaults:** `/docs`, `/redoc`, and `/openapi.json` return 404 when
  `ENVIRONMENT=production` unless `EXPOSE_DOCS=true`. Security headers (including a
  Content-Security-Policy for the web UI) are sent on all responses.

## Operational Hardening Checklist

- [ ] Configure `API_KEYS` with long random secrets (at least 16+ characters recommended).
- [ ] Set `ENVIRONMENT=production` so startup guards and docs gating apply.
- [ ] Configure Upstash Redis / Vercel KV for shared rate limits.
- [ ] Lock down `/metrics` at the edge/proxy if metrics should not be public.
- [ ] Keep dependencies updated (Dependabot is enabled) and monitor CI audit results.
- [ ] Rotate `OPENROUTER_API_KEY`, `SUPADATA_API_KEY`, and `API_KEYS` if exposed.
