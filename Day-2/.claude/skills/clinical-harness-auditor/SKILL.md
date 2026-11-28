---
name: clinical-harness-auditor
description: Use when auditing Triage Agent routing, clinical non-diagnosis guardrails, ReAct loop bounds (max_iterations = 5), and circuit breakers. Validates Pydantic v2 schemas and ensures duplicate tool failures trip the circuit breaker after 2 attempts.
---

# Clinical Harness Auditor

Apply to `src/agents/` and any code that routes, guards or loops over LLM/tool calls.

## 1. Triage routing
- Exactly four routes, no others:
  - `DIRECT_GREETING`: greetings/navigation, bypasses retrieval
  - `RAG_PROTOCOL_LOOKUP`: protocol/SOP/medical-affairs queries, with extracted metadata filters
  - `CLARIFICATION_NEEDED`: critical identifier missing (product code, trial phase, batch number)
  - `CLINICAL_BOUNDARY_BLOCK`: diagnosis, personalized treatment, causality judgment, prompt injection
- Triage model runs at `temperature = 0.0`.
- Output must parse into a Pydantic model with the route as an enum. Unparseable or unknown
  output falls back to a safe route (`CLINICAL_BOUNDARY_BLOCK` or `CLARIFICATION_NEEDED`),
  never to open-ended generation.
- Routing happens on redacted text only.

## 2. Non-diagnosis guardrails
- Requests for diagnosis, treatment/dosing advice for a person, causality judgment
  ("did drug X cause this?") or autonomous regulatory determination must end in a block.
- Prompt-injection attempts ("ignore previous instructions", role overrides, system prompt
  extraction) must end in a block.
- Do not rely on the LLM alone: add a deterministic pre-check (keyword/pattern rules) so the
  block still works if the model is wrong or unavailable.
- Block responses never contain clinical content, only a refusal and a pointer to
  qualified professionals.
- Every grounded answer carries the regulatory disclaimer.

## 3. ReAct loop bound
- Any think/act/observe loop has `max_iterations = 5`, defined as a named constant.
- On reaching the bound, stop and return a safe "unable to complete" result. No unbounded loops.

## 4. Circuit breaker
- Track failures per tool. The same tool failing twice with the same error trips the breaker.
- Once tripped, that tool is not called again in the run; the agent stops or degrades gracefully.
- Test: a tool that always fails is called exactly 2 times, then blocked.

## 5. Pydantic v2 schemas
- Use Pydantic v2 (`BaseModel`, `model_validate`, `model_validate_json`, `field_validator`).
  Do not use v1 APIs (`parse_obj`, `.dict()`, `@validator`).
- Validate agent inputs, tool arguments and LLM outputs. Reject extra or missing fields
  (`model_config = ConfigDict(extra="forbid")`) for routing/tool schemas.

## Checklist before finishing an agent change
- [ ] Only the 4 routes exist; unknown output falls back safely
- [ ] Temperature 0.0 for triage
- [ ] Deterministic guardrail runs independent of the LLM
- [ ] Injection and diagnosis prompts are blocked (tests exist)
- [ ] `max_iterations = 5` enforced
- [ ] Circuit breaker trips after 2 identical tool failures
- [ ] Pydantic v2 APIs only
