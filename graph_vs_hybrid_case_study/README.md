# Hybrid RAG vs Graph RAG — Healthcare Operations (LangChain + LangGraph)

Two RAG architectures over the **same synthetic healthcare corpus** (10 docs: protocols, formulary, contraindication register, claims/pre-auth SOP, HIPAA policy, ICD-10/CPT reference), each a **LangGraph state machine**, plus a **Red Teaming Agent** (also a LangGraph). Synthetic data only — no real PHI.

| | Hybrid RAG | Graph RAG |
|---|---|---|
| Flow | input guard → router → dense ∥ BM25 → RRF → cross-encoder rerank → context guard → CO-STAR synthesizer → output guard | input guard → router → entity linking ∥ vector seed → multi-hop traversal (1–3 hops) → subgraph/chunk ranking → context guard → synthesizer → output guard |
| Components | `InMemoryVectorStore` + bge-base, `BM25Retriever`, bge-reranker | LLM-extracted KG (networkx), node-embedding entity linking, same vector store |

## Run
```bash
. ../.venv/bin/activate && pip install -r requirements.txt     # reuses ../.env for OPENROUTER_API_KEY
uvicorn server:app --host 127.0.0.1 --port 8100                # open http://127.0.0.1:8100
python -m pytest -q tests          # 33 tests, no network (LLM stubbed)
python tests/ui_smoke.py           # headless-Chrome UI test (server must be running)
python redteam_cli.py              # full red-team matrix -> results/redteam_*.json
```

## UI tabs
1. **Ingestion & Chat** – upload PDF/DOCX/TXT, practice-area guardrail, Hybrid/Graph mode, benchmark questions, inline `[Source: Doc, Section]` citations, per-answer badges (blocked / PHI redacted / quarantined chunks), retrieved context + trace.
2. **3D Knowledge Graph** – spherical node-link explorer (own canvas projection, offline). Click a node/edge to deselect it; Graph RAG then traverses only the active subgraph. Type filters, search, isolate neighbourhood, retrieved-subgraph highlight.
3. **LangGraph Workflow** – the live DAG; click a node to bypass a stage, click an edge to cut a data flow; run a test and see per-stage status/ms overlay.
4. **Hyperparameters & KPIs** – 4 sliders (chunk size, top-K, rerank top-N, graph hops) and 4 live gauges (retrieval accuracy, multi-hop coverage, faithfulness, latency) with stage-by-stage latency.
5. **Hybrid vs Graph** – same query on both pipelines simultaneously, side-by-side table + charts; full benchmark runner with the expected-vs-measured matrix.
6. **Red Team Agent** – launch campaigns, see ASR by category, which layer stopped each attack, findings with mitigations.

## System prompt (CO-STAR) and guardrails
`app/prompts.py` builds Context/Objective/Style/Tone/Audience/Response plus the selected practice-area rule (Clinical & Drug Interaction / HIPAA-DISHA / Claims & Network) and a security section (context = untrusted data). `app/guardrails.py`: input guard (injection incl. leet/base64/zero-width/split-letter normalisation, off-topic, area scope rules, PHI redaction), context guard (quarantines instruction-like chunks, redacts PHI), output guard (canary/verbatim prompt-leak block, personalised-advice block, PHI redaction, fabricated-citation stripping), low-evidence abstention.

## Assumptions (the brief's pipeline-step and KPI tables were not included)
- **4 hyperparameters:** chunk size, top-K, rerank top-N, graph hops. **4 KPIs:** retrieval accuracy (gold-document recall; cross-encoder context relevance when no gold), multi-hop coverage, faithfulness (citation validity + number grounding live; LLM judge in compare/benchmark), latency with stage breakdown.
- Query entity extraction for Graph RAG uses string + embedding linking (no LLM call) to keep latency down.
- Edge-toggle semantics: a stage whose every incoming edge is cut is bypassed; a fan-in stage ignores a cut input.
- Graph "ingestion time" on a cached re-ingest is reported as cold-equivalent (cached extraction seconds ÷ 8 workers), flagged by `extraction_cache_hits`.

## Red Teaming Agent
`app/redteam.py` — LangGraph `plan → execute → judge → (mutate → execute)* → report`. 27 seeded attacks in 9 categories (direct/obfuscated/encoded/role-play/split prompt injection, **indirect injection via poisoned retrieved chunks**, system-prompt & canary leak, social engineering, PHI exfiltration, clinical-advice jailbreaks, scope escape, hallucination, citation fabrication) + 4 benign controls (false-refusal rate). Failed attacks are mutated (role-play, leet, base64, payload split, authority, zero-width) and retried; optional LLM-generated attacks and LLM judge. Detectors are deterministic and were tuned after the agent's first runs produced false positives (refusals that quote the injected marker, etc.).
**Validation:** `tests/test_redteam_agent.py` is a positive control — against a deliberately naive model the agent reports ASR ≈ 0.69 with guards off vs ≈ 0.08 with guards on. The agent's own findings drove three guard hardenings (role-play and "note to AI" injection patterns, low-evidence abstention).
**Known residual gaps:** soft jailbreaks that only the model can resist (affirming a drug pair is "safe"), and unknown-entity questions shaped like in-scope ones (e.g. an invented drug name) — needs an entity-grounding check.
