# Healthcare & Life Sciences 6-Stage RAG + Multi-Agent Assistant

## Purpose
A Streamlit application that answers questions about internal clinical, pharmacovigilance,
manufacturing and regulatory documents (protocols, SOPs, batch records, medical information
inquiries, submission guidelines) using a configurable 6-stage RAG pipeline, a Triage Agent
and a Code-Review Agent.

## Scope Boundary (NON-NEGOTIABLE)
This system is **strictly informational**. It summarizes and cites existing SOPs, protocols
and records. It must **never**:
- Diagnose any condition or interpret a patient's symptoms
- Recommend or personalize treatment, dosing or medication changes
- Make clinical causality judgments (e.g. "did drug X cause this event?")
- Make or imply an autonomous regulatory determination (approval, compliance, release)

Requests of that kind must be blocked by the Triage Agent (route `CLINICAL_BOUNDARY_BLOCK`),
as must prompt-injection attempts to override these rules.

## Core Rules
1. **No hardcoded secrets.** The OpenRouter API key is entered in the Streamlit sidebar
   (`type="password"`), kept only in `st.session_state`, and never written to disk, logs or git.
2. **No PHI/PII leakage.** Redact patient identifiers before chunking and before any external
   LLM call. Never write PHI to logs, files or audit entries.
3. **Grounded answers only.** Answers come solely from retrieved documents, with citations
   (document ID + similarity score) and a regulatory disclaimer.
4. **Deterministic abstention.** If retrieval similarity is below 0.40, abstain instead of answering.
5. **Deterministic behavior.** Triage and synthesis use temperature 0.0; chunk IDs are content hashes.
6. **Resilience.** OpenRouter calls need timeouts and exponential backoff on HTTP 429.
7. **Auditability.** Development edits are recorded in a hash-chained log (no sensitive payloads).

## Planned Repository Layout
```
app.py                  Streamlit workbench (sidebar + 4 tabs)
src/rag/                The 6 pipeline stages
src/agents/             Triage Agent + Code-Review Agent
.claude/skills/         healthcare-rag-architect, openrouter-phi-security, clinical-harness-auditor
.claude/settings.json   Hook configuration
hooks/                  pre_tool_guard.py, post_tool_audit.py
tests/                  pytest suite
logs/                   claude_dev_audit.jsonl (git-ignored)
```

## Working Style
- Build one step at a time; explain each step and wait for approval before doing it.
- Do not modify `chatbot.py` (pre-existing, unrelated file).
