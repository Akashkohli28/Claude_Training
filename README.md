# Day 4 — Healthcare RAG projects

| Folder | What it is |
|---|---|
| [`_day4_healthcare_hybrid_rag/`](_day4_healthcare_hybrid_rag/) | Local hybrid (dense + BM25) RAG support agent: ChromaDB, RRF, cross-encoder rerank, OpenRouter generation, FastAPI + vanilla-JS UI, eval harness (KPIs, load test, ASR WER). |
| [`_day4_graph_vs_hybrid_case_study/`](_day4_graph_vs_hybrid_case_study/) | Hybrid RAG vs Graph RAG, both as LangGraph state machines, with CO-STAR practice-area guardrails, 3D knowledge-graph explorer, workflow DAG UI, benchmark, and a Red Teaming Agent. |

Both use synthetic data only (no real PHI). Set `OPENROUTER_API_KEY` in a git-ignored `.env` (see each project's `.env.example` / README). Each project's README has run instructions.
