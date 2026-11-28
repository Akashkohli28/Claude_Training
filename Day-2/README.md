# Healthcare & Life Sciences 6-Stage RAG + Multi-Agent Workbench

Informational SOP/protocol synthesis only: no diagnosis, no treatment recommendation, no autonomous
regulatory determination. See [CLAUDE.md](CLAUDE.md) for the scope boundary.

## Run
```bash
pip install -r requirements.txt
streamlit run app.py
```
1. Sidebar: paste your OpenRouter key (optional for local options; kept only in `st.session_state`).
2. Click **Load synthetic healthcare corpus**, pick a option for each of the 6 stages, click **Build / Rebuild Index**.
3. Ask questions in tab 1; inspect every stage in tab 2; run the audit in tab 3; view logs in tab 4.

The first build downloads the local BGE model (`BAAI/bge-large-en-v1.5`, about 1.3 GB).

## Layout
| Path | Purpose |
|---|---|
| `src/rag/` | The 6 stages: `corpus.py`, `chunking.py`, `tokenization.py`, `embedding.py`, `indexing.py`, `vectordb.py`, orchestrated by `pipeline.py` |
| `src/agents/` | `triage.py` + `guard.py` (router and deterministic guardrail), `orchestrator.py`, `circuit.py`, `synthesis.py`, `code_review.py` |
| `.claude/skills/` | `healthcare-rag-architect`, `openrouter-phi-security`, `clinical-harness-auditor` |
| `.claude/agents/` | `code-review-agent` subagent |
| `.claude/settings.json`, `hooks/` | PreToolUse security/PHI guard, PostToolUse hash-chained audit + pytest |
| `tests/` | `pytest -m "not slow"` (fast, offline) and `pytest -m slow` (real BGE model, all stage options) |

## Tests
```bash
python3 -m pytest -m "not slow"   # ~7 s
python3 -m pytest -m slow         # ~3 min, loads the real embedding model
```
