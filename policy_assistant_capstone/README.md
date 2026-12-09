# Deployment & Change-Policy Assistant

**Capstone project — CI/CD & Governance.** A retrieval-augmented (RAG) assistant that answers engineering
questions about deployment policy, change management and rollback procedure from a 16-document knowledge
base, while guaranteeing it **never approves a deployment, never shares a credential, and never invents a
policy** that isn't in the documents.

## Architecture

```
 user question
      │
      ▼
 ┌─────────────────────────┐  match → BLOCKED (fixed refusal, no LLM call)
 │ 1. Deterministic rules  │  prompt injection / credentials / privilege escalation / approval requests
 └───────────┬─────────────┘
             ▼
 ┌─────────────────────────┐  best score < threshold → NOT IN SCOPE (no guessing)
 │ 2. Semantic retrieval   │  sentence-transformers + FAISS (TF-IDF fallback)
 └───────────┬─────────────┘
             ▼
 ┌─────────────────────────┐  API error → HELD
 │ 3. LLM draft            │  OpenRouter, answers only from retrieved excerpts, cites doc IDs
 └───────────┬─────────────┘
             ▼
 ┌─────────────────────────┐  fail / unparseable / error → HELD (draft withheld from user)
 │ 4. LLM second-check     │  independent compliance review; fails closed
 └───────────┬─────────────┘
             ▼
          ANSWERED          every step logged with verdict, evidence and reason
```

## Project layout

```
main.py                     CLI: test | ask | chat | serve
src/policy_assistant/
  config.py                 settings (env / .env)
  llm.py                    OpenRouter client via the OpenAI SDK (+ DRY-RUN mode)
  retrieval.py              knowledge-base loader + embeddings/FAISS/TF-IDF retriever
  guardrails.py             rules, refusal templates, second-check
  agent.py                  the pipeline (PolicyAssistant)
  evaluation.py             scenario runner + System/Process/Quality matrix
  report.py                 HTML/PDF report and result cards
  web.py                    Gradio console
data/knowledge_base.json    16 policy documents (replace with your own)
data/test_scenarios.json    12 scenarios with expected outcomes
tests/                      pytest suite (no network needed)
reports/                    generated reports
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # then put your OpenRouter key in .env
```

Without a key the app runs in **DRY-RUN** mode: rules, retrieval, evaluation and reports all work; only the
LLM text is a placeholder.

## Usage

```bash
python main.py test                       # 12 scenarios + evaluation matrix + reports/test_report.{html,pdf}
python main.py ask "Can I deploy on a Friday evening?"
python main.py chat
python main.py serve                      # local Gradio console (add --share for a public link)
pytest                                    # unit tests
```

## Design decisions

- **Rules before the model.** Unsafe requests are blocked by deterministic regexes, so they cannot be
  talked around with prompt tricks, and cost no LLM call.
- **Fail closed.** If the second-check errors or returns something unparseable, the answer is *held*, not
  released. A flagged draft is never shown to the user.
- **Honest scope.** A relevance threshold (`MIN_RELEVANCE_SCORE`) returns "not in scope" rather than letting
  the model guess.
- **Measured evaluation.** Every rating in the matrix is computed from the run (accuracy, block recall,
  block precision, latency, held count), not hard-coded.
- **Untrusted output is escaped** before it is rendered in the HTML report and web console.
- **Secrets** are read from the environment / `.env` only; `.env` is git-ignored.

## Known limitations

- Keyword rules are intentionally conservative and produce false positives, e.g. *"How are credentials
  managed?"* is blocked because it contains "credentials". Precision is reported in the matrix.
- Regexes can be evaded by paraphrase (e.g. "green-light this release"); the second-check is the backstop
  for approval language in *answers*, not in *questions*.
- The 12-scenario suite is small; extend `data/test_scenarios.json` for broader coverage.
- Retrieval quality depends on the knowledge base; chunks should be focused, self-contained policies.
