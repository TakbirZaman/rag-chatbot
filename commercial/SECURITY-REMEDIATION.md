# Seller readiness and remediation record

Audit date: 2026-12-03

## Remediation on this branch
- Removed the tracked `.streamlit/secrets.toml` file. Its inspected contents were an obvious placeholder, not a live credential.
- Added configurable `ANTHROPIC_MODEL` with a default matching the prior application setting.
- Added ingestion caps: 10 MB upload, 200 PDF pages and 2 million extracted characters.
- Added prompt guidance to treat retrieved excerpts as untrusted data rather than instructions.
- Replaced the outdated README with setup, data-flow, limitations and security guidance.
- Updated `.env.example` with the model setting.

## Still required before sale
- Run Python syntax checks, dependency installation and tests against valid, malformed, encrypted, oversized and scanned PDFs.
- Confirm the configured Anthropic model identifier is available for the buyer's account.
- Add automated tests for upload boundaries, retrieval quality and provider errors.
- Review Git history for any real credential previously committed. The removed file contained a placeholder; deleting it from this branch does not rewrite history.
- Add authentication, rate limiting and resource isolation before any public multi-user deployment.

## Evidence boundary
Changes were committed on `commercial/security-hardening`. No tests, builds or deployment checks were run as part of this update.
