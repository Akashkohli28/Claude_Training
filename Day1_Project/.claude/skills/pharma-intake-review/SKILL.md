---
name: pharma-intake-review
description: Use when reviewing the Pharma Safety Intake Tracker's intake form, report validation, status transitions, or audit records. Produces a prioritised, review-only checklist of findings and suggested tests. Never makes clinical, causality, or reportability judgments.
---

# Pharma Intake Review

Review only. Do not edit files unless asked. Report findings as
P1 (boundary/safety), P2 (correctness/auditability), P3 (polish), each with
file:line, why it matters, and a suggested test.

## Hard boundaries (any violation is P1)
- No causality assessment, treatment advice, reportability or seriousness
  determination, or other clinical/regulatory decision, in code, UI text or docs.
- Do not judge whether a report's *content* is clinically significant. Review the
  software's handling of it only.

## Checklist
1. **Data minimisation**: no patient identifiers, contact details or unneeded
   personal fields in the form, schema, logs or audit rows.
2. **Fictional data**: placeholders, fixtures and tests are clearly synthetic; the UI
   warns against real identifiers.
3. **Required fields**: every common field and the AE-only fields (event
   description, onset date) are enforced server-side, not just in the UI. PQC does not
   demand AE fields.
4. **Validation**: whitespace-only is rejected, dates are sanity-checked, dropdown
   values are checked, and messages are specific and shown together.
5. **Error handling**: failed validation or a DB error saves nothing (no partial
   writes) and shows a clear message without leaking internals.
6. **Status workflow**: only New → In Review → Closed; no skipping, reopening or
   repeats; enforced in storage, not only by hiding buttons; the change is visible.
7. **Auditability**: creation and every status change write an audit row (reference,
   action, from/to, timestamp) atomically with the change; no report text in audit
   rows or dev logs.
8. **Tests**: each rule above has a test, including negative cases; tests use
   temporary databases and synthetic data.

## Output
Prioritised findings, then a list of suggested tests for gaps. State what was
reviewed and what was not.
