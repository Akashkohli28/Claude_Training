---
name: openrouter-phi-security
description: Use when building UI components or OpenRouter client wrappers. Verifies st.session_state isolation of the UI-supplied OpenRouter API key (type='password'), ensures zero secrets or PHI are written to disk, logs or git, redacts queries before external LLM calls, and enforces timeouts plus exponential backoff on HTTP 429.
---

# OpenRouter & PHI Security

Apply to `app.py`, any Streamlit UI code, and any code that calls OpenRouter.

## 1. API key handling
- The key is entered only via `st.text_input(..., type="password")` in the sidebar.
- Store it only in `st.session_state`. Never in module globals, env files, config files,
  cache files, `st.cache_*`, or source code.
- Never hardcode a key (pattern `sk-or-v1-...`), not even in tests or examples. Build fake
  keys at runtime in tests (e.g. `"sk-or-v1-" + "x" * 20`) if a pattern is needed.
- If the key is empty or cleared, halt all LLM calls immediately and show a clear UI warning
  (`st.warning`). No silent fallback, no call attempt.
- Never print, log or echo the key; mask it in any diagnostic output.

## 2. Zero secrets / PHI persistence
- No secrets or PHI in files, logs, git, exceptions, tracebacks shown to users, or audit
  entries. Audit entries contain only timestamp, filename, line delta and hashes.
- Log request metadata (model, status, latency, token counts), never prompt or response text
  that could contain PHI.
- `.gitignore` must cover `logs/`, `.env`, index files and caches.

## 3. Redact before external calls
- Every query passes through PHI/PII redaction BEFORE it reaches any OpenRouter call
  (triage, embeddings, synthesis). Redaction is the first step in the request path.
- Only the redacted text may be stored, cached or logged.

## 4. Resilience
- Every OpenRouter HTTP request sets an explicit timeout (e.g. 30s). No unbounded waits.
- On HTTP 429, retry with exponential backoff (1s, 2s, 4s, ...) up to a fixed retry cap
  (e.g. 4 attempts). After the cap, fail with a clear user-facing message.
- Do not retry non-transient errors (400, 401, 403); surface them clearly.
- Handle timeouts and connection errors without leaking request contents.

## 5. Connection test
- The sidebar "Test Connection" badge uses a minimal, PHI-free request and shows
  connected / invalid key / rate-limited / unreachable.

## Checklist before finishing a UI or client change
- [ ] Key only in `st.session_state`, `type="password"`
- [ ] Cleared key halts LLM calls with a visible warning
- [ ] No key, secret or PHI in code, logs, files or git
- [ ] Redaction occurs before every external call
- [ ] Timeout set on every request
- [ ] 429 handled with exponential backoff and a retry cap
