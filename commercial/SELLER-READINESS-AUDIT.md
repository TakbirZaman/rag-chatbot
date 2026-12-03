# Commercial readiness audit

Audit date: 2026-12-03  
Scope: README, application source, requirements and ignore rules. No credentials were displayed or tested.

## Product summary
Streamlit document Q&A prototype using PDF/text extraction, TF-IDF-style local retrieval and an Anthropic API for generated answers.

## Release blockers and risks
- The repository tree contains `.streamlit/secrets.toml` even though the file is listed in `.gitignore`. Inspect the tracked file privately. If it contains a real API key or other credential, revoke/rotate it immediately, remove it from the current tree, and purge it from Git history as appropriate. Do not publish the value in issues or logs.
- Add upload size, page-count and extracted-text limits before parsing PDFs; handle malformed/encrypted PDFs and parser failures safely.
- The current retrieval index is in-memory and uses lexical TF-IDF-style scoring. Document that it is not a persistent vector database and may miss semantic matches.
- Treat retrieved document text as untrusted prompt input; add explicit prompt-injection boundaries and test adversarial documents.
- Define retention/deletion behavior for uploaded documents, extracted text, chat history and provider-side requests.
- Pin a tested dependency lockfile and add tests for parsing, chunking, retrieval, empty documents, oversized files and provider errors.
- Confirm the configured model identifier is available to the buyer's account and make model/provider selection configurable rather than relying on a hard-coded value.

## Commercial packaging
Position as a lightweight prototype/starter kit, not an enterprise RAG platform. Include API-key setup, provider cost disclosure, data-flow diagram, privacy/retention policy and supported file formats.

## Status
**Do not publish as a paid package until the tracked secrets file is checked and credential hygiene is resolved.** No secret value is reproduced in this report.
