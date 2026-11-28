# PwC India Advisory — Standard vs HyDE vs Graph RAG benchmark

LangChain + LangGraph implementation of the problem statement: three RAG engines over the same corpus, CO-STAR
prompting with per-practice-area guardrails, a 5-tab Streamlit UI and a 4-KPI benchmark.

## Run
```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
export OPENROUTER_API_KEY=...       # or ANTHROPIC_API_KEY; without either the app runs in offline extractive mode
streamlit run app.py                # UI
python run_benchmark.py --scope     # CLI benchmark
```
`RAG_MODEL` overrides the model (OpenRouter default `anthropic/claude-haiku-5.5`; Anthropic default `claude-opus-5-5`). `RAG_OFFLINE=1` forces offline mode.

## Layout
| Spec item | Where |
|---|---|
| CO-STAR prompt, practice-area guardrails, hyperparameters | `rag/config.py` |
| Step 1 ingestion (PDF/DOCX/TXT/JSON/CSV + provenance) | `rag/ingest.py` |
| Step 2/3 clause-aware 600/60 chunking, sub-word token count, entity normalisation | `rag/chunking.py`, `rag/entities.py` |
| Step 4 embeddings: bge-large-en-v1.5 (1024-d) + Node2Vec-style graph embeddings | `rag/embeddings.py` |
| Step 5/6 dual index: Chroma HNSW + BM25 + NetworkX entity graph | `rag/index.py` |
| Standard / HyDE (N=3) / Graph RAG (LangGraph: expand → hybrid → RRF → rerank → synthesis, with a hop-widening cycle) | `rag/pipelines.py` |
| KPIs: RCR, faithfulness, entity-relation accuracy, latency | `rag/metrics.py`, `rag/benchmark.py` |
| UI tabs 1–5 | `app.py` |
| Sample corpus (synthetic) and eval set | `data/`, `eval/eval_set.json` |

## Honest caveats
* The bundled corpus is **synthetic** (12 short documents) so the demo is self-contained; it is not real law or regulation.
* Without `sentence-transformers` the embedder is a hashed 1024-d fallback, not bge-large. Without an API key,
  HyDE passages and answers come from deterministic offline fallbacks. Either way the numbers are for *relative*
  comparison on a toy corpus — re-run on your real corpus with bge + Claude before quoting figures.
* Faithfulness is a lexical-grounding proxy; use an LLM judge for audit-grade scoring.
* Entities/relations are rule-based offline; with an API key, Claude-extracted triples are merged in at index build
  (`use_llm_extraction=True`; off by default to avoid per-chunk cost).
* Neo4j and Qdrant (named in the spec) are not wired in; NetworkX and Chroma are used. The index class is the seam to swap.
* The latency table in Tab 5 labelled "spec" is the design expectation from the problem statement, not a measurement.
