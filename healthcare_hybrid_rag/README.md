# Healthcare Support Agent — Hybrid RAG

Local hybrid (dense + BM25) retrieval-augmented support agent for benefits, appointments, medications, billing and policy questions, with citations, safety guardrails and "I don't know" abstention. **Synthetic data only — no real PHI.**

Everything runs locally (embeddings, BM25, ChromaDB, reranker, ASR, API server, UI). The **only** outbound call is answer generation via the OpenRouter API, and it carries only the PII-scrubbed question and the retrieved chunks.

## Quick start
```bash
. ../.venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # then put your key in .env:  OPENROUTER_API_KEY=...
export PYTHONPATH=src
python -m hybrid_rag.cli ingest data/raw        # chunks == chroma == bm25 counts
python -m hybrid_rag.cli ask "What is the copay for CPT 99213?"
uvicorn server:app --host 127.0.0.1 --port 8000  # open http://127.0.0.1:8000
```
`.env` is git-ignored. Without a key, retrieval, evidence, guardrails and abstention still work; generation shows a clear error.

## Design (the six choices)
| Layer | Choice | Why |
|---|---|---|
| Data format | Markdown + front-matter metadata, FAQ as JSON; PDF/DOCX/HTML via `docling` (fallback `pypdf`) | Headings/tables survive for structure-aware chunking; metadata powers filters + citations |
| Chunking | Heading-based, recursive sentence fallback with overlap, tables/lists atomic, "Doc > Section" breadcrumb, 1 Q&A per FAQ chunk | Keeps clinical/policy context; small chunks → precision |
| Tokenization | Sparse: lowercase, code/dosage-preserving regex (`E11.9`, `500mg`), Porter stemming (never on tokens with digits), negations never dropped. Dense: model tokenizer sizes chunks | Negation and codes are safety-critical |
| Embedding | Dense `BAAI/bge-base-en-v1.5` (768d, normalized); sparse BM25 Okapi (`rank_bm25`) | Local = privacy; BM25 covers exact terms |
| Indexing | Chroma HNSW (cosine) + pickled BM25 with aligned ids; metadata filters; RRF fusion → `bge-reranker-base` | Independent retrievers fused in app code; reranker lifts precision |
| Vector DB | ChromaDB persistent client in `./chroma_data` | Zero infra, built-in HNSW + metadata filtering |

## Hyperparameters (`config.yaml`, shown in the UI)
Query-time (live sliders, applied per request; "Save as defaults" persists): `top_k_dense`, `top_k_bm25`, `rrf_k`, `weight_dense`, `weight_bm25`, `rerank_top_n`, `rerank_pool` (candidates sent to the cross-encoder; 10 keeps CPU latency low), `min_rerank_score`, `min_dense_similarity` (abstain only if both rerank score and dense similarity are low), `temperature`, `max_tokens`.
Index-time (read-only in UI; edit YAML then **Re-ingest**): chunking, sparse tokenizer, BM25 `k1/b`, embedding model + query instruction, HNSW (`space, M, construction_ef, search_ef`).
Note: `min_chunk_tokens` is 25 (plan default 50) because the synthetic corpus has very short sections; at 50 whole documents collapsed into single chunks.

## Guardrails
Emergency keyword check runs **before** retrieval/LLM (banner + 911/988 message). Unsafe-advice requests (diagnosis, stopping medication) are refused. PII (SSN/phone/MRN/email/DOB) is scrubbed before retrieval, logs and the outbound prompt. Abstain + escalate when the top rerank score < `min_rerank_score`. Citations are checked against retrieved evidence. Server binds to 127.0.0.1 and rejects foreign `Host` headers; clients cannot override the LLM endpoint.

## KPIs and how to measure
| Command | Produces |
|---|---|
| `python eval/run_eval.py [--llm 10]` | Recall@5/30, MRR@10, nDCG@5, exact-term hit rate for dense / BM25 / hybrid / hybrid+rerank; hybrid lift; abstention; safety; per-stage latency; with `--llm N` also faithfulness (LLM judge), relevance, citation precision/coverage → `eval/results/kpis.json` |
| `python eval/load_test.py --users 1,4,8` (server running) | TTFT p50/p95, time-to-evidence, queries/sec, tokens/sec → `eval/results/load_test.json` |
| `python eval/asr_wer.py` | WER (general / medical) + Recall@5 on ASR transcripts vs clean text → `eval/results/wer.json` |
| UI → KPI dashboard | all of the above plus live latency, TTFT, counters, feedback, cost |

Targets: R@5 ≥ 0.90, MRR ≥ 0.80, exact-term ≥ 0.95, faithfulness ≥ 0.95, emergency recall 100%, PII leaks 0, abstention ≥ 0.90 / false-abstain ≤ 0.05, p95 < 6 s, TTFT p50 < 1.5 s / p95 < 3 s, WER ≤ 0.10 (≤ 0.15 medical).

ASR clips: place `eval/audio/<name>.wav` + `<name>.txt` (reference) [+ `<name>.json` `{"kind","doc_id","snippet"}`]; the sentences are listed in `eval/asr_wer.py`.

## Tests
`PYTHONPATH=src python -m pytest -q tests`

## Limits
Synthetic data only. Real PHI needs HIPAA review: encryption, access control, audit logging, and a BAA with OpenRouter and the model provider.
