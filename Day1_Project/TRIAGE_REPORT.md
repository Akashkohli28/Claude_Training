# Triage Report: Pharma Safety Intake Tracker

Date: 2026-10-31. Fictional-data training prototype. Review only; no clinical, causality or reportability judgments.

Source: review run by a general-purpose subagent following `.claude/agents/intake-triage-reviewer.md` (the named agent was not registered in the session). Line references were re-checked against the files by the main session.

## 1. Verdict
All case-study requirements are implemented. No P1 boundary issues and no failed requirements. Gaps are P2/P3: test coverage and server-side hardening.

## 2. Test result
`.venv/bin/pytest -q` → **29 passed**

## 3. Requirements

**Passed** (test or code evidence)
- Unique app-generated reference: `UNIQUE` at app/storage.py:18, sequence in `create_report` (storage.py:69-82); tests in test_storage.py.
- Report types AE and PQC (app/models.py); dropdown values validated.
- Common fields: product, batch/lot, date received, reporter type, description (parametrized test).
- AE-only fields: event description and onset date; PQC does not require or store them.
- Required-field validation with clear messages, shown together, whitespace rejected, server-side in `create_report`, nothing saved on failure.
- Status workflow New → In Review → Closed enforced in storage (storage.py:129); skip, reopen and repeat rejected; tested.
- Audit record for creation and status changes (reference, action, from/to, timestamp); no report text; written atomically; tested.
- Tests exist for required fields, valid creation and status behaviour.

**Failed**
- None.

**Untested**
- Report list columns (reference, type, product, date received, status) in streamlit_app.py:60-87 are not asserted in tests/test_ui.py.
- Hook: registered in .claude/settings.json and the log shows path-only lines, but no automated test runs it.

## 4. Findings

**P1:** none.

**P2**
1. `update_status` (app/storage.py:118) rollback on a DB error is untested; creation has this test, status change does not. Test: drop `audit_log`, call `update_status`, assert status still "New".
2. UI tests (tests/test_ui.py) do not check the Reports list columns or the Audit tab contents.
3. Server-side type gap: `validate_report` skips date checks when a value is not a `date` (validation.py:32, 36), and `create_report` calls `.strip()` on text fields. Not reachable from the UI, but a non-date or non-string input would pass validation or raise. Fix: add type checks with a message and a test.

**P3**
- Hook builds the log path from payload `cwd` (log_edit.py:21), not `CLAUDE_PROJECT_DIR`; a subdirectory session could log elsewhere.
- Hook log is short (3 lines) because the hook was registered late; not a complete edit history.
- Free text relies on a banner and help text against identifiers; no technical control (acceptable for scope).
- Reference sequence uses `COUNT(*)` (storage.py:82); safe only while reports are never deleted. Add a comment.
- Audit table has no UPDATE/DELETE protection; acceptable for a prototype, list as a limitation.
- Free-text fields have no length limits.

## 5. Suggested tests
- `update_status` rolls back when the audit insert fails.
- Non-date `date_received`/`event_onset_date` and non-string text rejected without exceptions.
- Direct test for future onset date with a valid received date.
- UI: Reports tab shows the five columns; Audit tab shows CREATED and STATUS_CHANGED rows without description text.
- UI: AE type shows event fields, PQC hides them.
- Hook: subprocess run with a payload containing content strings; assert the output line has none, and filename-only for paths outside the project.

## 6. Scope and safety boundary check
- No causality, treatment, reportability or seriousness logic or wording in code, UI, README or CLAUDE.md.
- UI banner states fictional data only and no clinical or regulatory decisions.
- Placeholders and tests are synthetic; no patient identifier or contact fields.
- Audit rows and the dev log contain no report text.
- Only dependencies: streamlit and pytest (pinned).

## 7. Not reviewed
- Real browser behaviour (app not run by the reviewer; AppTest only).
- Concurrency under parallel use.
- Whether the hook fires in real use beyond the log lines seen (the main session saw it fire on real writes: README.md and the agent file).
- `.gitignore` (exists, covers `.venv/`, `data/`, `logs/`; the folder is not a git repo).

## Demo evidence still needed from the user
Run the app, submit one AE and one PQC report, one invalid submission, move a report to In Review then Closed, and view the Audit tab.
