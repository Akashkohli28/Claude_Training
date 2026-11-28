"""Healthcare & Life Sciences 6-Stage RAG + Multi-Agent Workbench (Streamlit).

Run:  streamlit run app.py

Safety: informational SOP/protocol synthesis only - never diagnosis, treatment recommendation
or autonomous regulatory determination. The OpenRouter key lives only in st.session_state.
"""
from __future__ import annotations

import json

import pandas as pd
import streamlit as st
from pydantic import ValidationError

from src.agents.code_review import CodeReviewAgent
from src.agents.orchestrator import QueryOrchestrator
from src.audit import read_entries, verify_chain
from src.openrouter_client import MissingAPIKeyError, OpenRouterClient, OpenRouterError
from src.rag.config import (
    CHUNK_OVERLAP, CHUNK_TOKENS, CHUNKING_OPTIONS, CORPUS_DIR, CORPUS_OPTIONS, DISCLAIMER, EMBEDDING_OPTIONS,
    HNSW_EF_SEARCH_DEFAULT, INDEX_OPTIONS, LOGS_DIR, TOKENIZER_OPTIONS, VECTORDB_OPTIONS, PipelineConfig,
)
from src.rag.pipeline import PipelineError, RAGPipeline
from src.rag.redaction import redact
from src.rag.synthetic import write_synthetic_corpus

st.set_page_config(page_title="Healthcare RAG Workbench", page_icon="🧬", layout="wide")

TRIAGE_MODELS = ["qwen/qwen-2.5-7b-instruct", "meta-llama/llama-3.2-3b-instruct", "meta-llama/llama-3.1-8b-instruct"]
SYNTH_MODELS = ["openai/gpt-4o-mini", "anthropic/claude-3.5-haiku", "meta-llama/llama-3.3-70b-instruct",
                "qwen/qwen-2.5-72b-instruct"]
CUSTOM = "Custom model ID..."
DEV_AUDIT = LOGS_DIR / "claude_dev_audit.jsonl"
RUNTIME_AUDIT = LOGS_DIR / "runtime_audit.jsonl"

ROUTE_COLORS = {"DIRECT_GREETING": "blue", "RAG_PROTOCOL_LOOKUP": "green",
                "CLARIFICATION_NEEDED": "orange", "CLINICAL_BOUNDARY_BLOCK": "red"}
CONN_BADGES = {
    "connected": ("Connected", "green"), "invalid_key": ("Invalid key", "red"), "no_key": ("No key", "gray"),
    "rate_limited": ("Rate limited", "orange"), "unreachable": ("Unreachable", "red"), "error": ("Error", "red"),
}

# ------------------------------------------------------------------------------ state
for name, default in {"telemetry": [], "chat": [], "pipeline": None, "build_trace": None, "built_cfg": None,
                      "conn_status": None, "audit_report": None, "probe": None}.items():
    st.session_state.setdefault(name, default)


def make_client() -> OpenRouterClient:
    """Fresh client per interaction: the key is read from session_state and never stored elsewhere."""
    return OpenRouterClient(st.session_state.get("openrouter_api_key"), telemetry=st.session_state.telemetry)


def _on_key_change() -> None:
    st.session_state.conn_status = None


def model_picker(label: str, options: list[str], key: str) -> str:
    choice = st.selectbox(label, options + [CUSTOM], key=key)
    if choice == CUSTOM:
        return st.text_input(f"{label} (custom)", key=f"{key}_custom").strip()
    return choice


# ------------------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("OpenRouter & Pipeline Control Center")
    st.text_input("OpenRouter API Key", type="password", key="openrouter_api_key",
                  placeholder="sk-or-v1-...", on_change=_on_key_change,
                  help="Kept only in this browser session. Never written to disk, logs or git.")
    has_key = bool((st.session_state.get("openrouter_api_key") or "").strip())
    c1, c2 = st.columns([1, 1])
    if c1.button("Test Connection", width="stretch"):
        with st.spinner("Testing..."):
            st.session_state.conn_status = make_client().test_connection()
    status = st.session_state.conn_status or ("no_key" if not has_key else None)
    with c2:
        if status:
            label, color = CONN_BADGES.get(status, ("Unknown", "gray"))
            st.badge(label, color=color)
        else:
            st.badge("Not tested", color="gray")
    if not has_key:
        st.warning("No API key: all LLM calls (triage, embeddings via OpenRouter, synthesis) are halted.")

    st.subheader("Models")
    triage_model = model_picker("Triage Model (temp 0.0)", TRIAGE_MODELS, "triage_model")
    synth_model = model_picker("Synthesis Generator Model", SYNTH_MODELS, "synth_model")

    st.subheader("6-Stage RAG Pipeline")
    corpora = st.multiselect("Stage 1 - Corpora Ingestion", list(CORPUS_OPTIONS), default=list(CORPUS_OPTIONS),
                             format_func=CORPUS_OPTIONS.get)
    chunking = st.selectbox("Stage 2 - Chunking", list(CHUNKING_OPTIONS), index=1, format_func=CHUNKING_OPTIONS.get)
    if chunking in ("fixed", "recursive"):
        cc1, cc2 = st.columns(2)
        chunk_tokens = cc1.number_input("Chunk tokens", 64, 4096, CHUNK_TOKENS, step=64)
        chunk_overlap = cc2.number_input("Overlap", 0, 1024, CHUNK_OVERLAP, step=8)
        st.caption(f"Overlap ratio {chunk_overlap / chunk_tokens:.1%} (must be 10%-15%)")
    else:
        chunk_tokens, chunk_overlap = CHUNK_TOKENS, CHUNK_OVERLAP
    tokenizer = st.selectbox("Stage 3 - Tokenization", list(TOKENIZER_OPTIONS), format_func=TOKENIZER_OPTIONS.get)
    embedding = st.selectbox("Stage 4 - Embeddings", list(EMBEDDING_OPTIONS), index=1, format_func=EMBEDDING_OPTIONS.get)
    index_kind = st.selectbox("Stage 5 - Index & Fusion", list(INDEX_OPTIONS), index=1, format_func=INDEX_OPTIONS.get)
    vectordb = st.selectbox("Stage 6 - Vector Database", list(VECTORDB_OPTIONS), format_func=VECTORDB_OPTIONS.get)
    top_k = st.slider("Top-K", 1, 10, 5)
    threshold = st.slider("Abstention similarity threshold", 0.0, 0.95, 0.40, 0.01,
                          help="Below this cosine similarity the system abstains instead of answering.")

    st.subheader("Corpus & Index")
    if st.button("Load synthetic healthcare corpus", width="stretch"):
        write_synthetic_corpus()
        st.success(f"Synthetic corpus ready in {CORPUS_DIR.relative_to(CORPUS_DIR.parents[1])}")
    n_files = sum(1 for f in CORPUS_DIR.rglob("*") if f.is_file()) if CORPUS_DIR.exists() else 0
    st.caption(f"{n_files} corpus files available")

    def current_config() -> PipelineConfig:
        return PipelineConfig(corpora=corpora, chunking=chunking, chunk_tokens=int(chunk_tokens),
                              chunk_overlap=int(chunk_overlap), tokenizer=tokenizer, embedding=embedding,
                              index=index_kind, vectordb=vectordb,
                              ef_search=int(st.session_state.get("ef_search", HNSW_EF_SEARCH_DEFAULT)),
                              top_k=top_k, abstain_threshold=threshold)

    try:
        cfg = current_config()
        cfg_error = None
    except ValidationError as exc:
        cfg, cfg_error = None, "; ".join(e["msg"] for e in exc.errors())
        st.error(cfg_error)

    b1, b2 = st.columns(2)
    if b1.button("Build / Rebuild Index", type="primary", width="stretch", disabled=cfg is None or not n_files):
        try:
            with st.spinner("Building 6-stage pipeline (first run downloads the local embedding model)..."):
                pipe = RAGPipeline(cfg, client=make_client())
                st.session_state.build_trace = pipe.build()
                st.session_state.pipeline, st.session_state.built_cfg = pipe, cfg.model_dump()
            st.success(f"Built {len(pipe.chunks)} chunks")
        except MissingAPIKeyError:
            st.error("This embedding option needs an OpenRouter API key. Enter it above or pick a local option.")
        except (PipelineError, OpenRouterError, ValueError) as exc:
            st.error(f"Build failed safely; previous index kept. ({type(exc).__name__}: {str(exc)[:160]})")
    if b2.button("Load persisted index", width="stretch", disabled=cfg is None):
        try:
            pipe = RAGPipeline(cfg, client=make_client())
            st.session_state.build_trace = pipe.load_persisted()
            st.session_state.pipeline, st.session_state.built_cfg = pipe, cfg.model_dump()
            st.success(f"Loaded {len(pipe.chunks)} chunks from {vectordb}")
        except (PipelineError, OpenRouterError, ValueError) as exc:
            st.error(f"Could not load: {str(exc)[:160]}")

pipeline: RAGPipeline | None = st.session_state.pipeline
if pipeline is not None and cfg is not None:
    pipeline.config.top_k = top_k                      # live-tunable without a rebuild
    pipeline.config.abstain_threshold = threshold
    if pipeline.built and "ef_search" in st.session_state:
        pipeline.set_ef_search(st.session_state["ef_search"])
    stale = {k: v for k, v in cfg.model_dump().items() if k not in ("top_k", "abstain_threshold", "ef_search")} != \
            {k: v for k, v in (st.session_state.built_cfg or {}).items() if k not in ("top_k", "abstain_threshold", "ef_search")}
    if stale:
        st.sidebar.info("Stage selections changed since the last build. Click Build / Rebuild Index to apply.")

# ------------------------------------------------------------------------------ main
st.title("🧬 Healthcare & Life Sciences RAG Workbench")
st.caption("Strictly informational SOP / protocol synthesis. No diagnosis, no treatment recommendations, "
           "no autonomous regulatory determinations. Queries are PHI-redacted before any external call.")
tab_chat, tab_xray, tab_review, tab_audit = st.tabs([
    "1. Triage & Grounded Chat", "2. Pipeline X-Ray Inspector", "3. Code-Review & Debug Console", "4. Hooks & Governance Audit",
])


def render_result(r: dict) -> None:
    b1, b2, b3 = st.columns([2, 2, 1])
    with b1:
        st.badge(f"Triage: {r['route']}", color=ROUTE_COLORS.get(r["route"], "gray"))
        st.caption(f"router: {r['decision'].get('source')} | {r['decision'].get('reason', '')[:90]}")
    with b2:
        red = r["redaction"]
        if red["total"]:
            st.badge(f"PHI redacted: {red['total']} item(s)", color="orange")
            st.caption(", ".join(f"{k}x{v}" for k, v in red["counts"].items()))
        else:
            st.badge("PHI redaction: clean", color="green")
    with b3:
        st.badge(r["mode"], color="gray")
    for w in r["warnings"]:
        st.warning(w)
    if r["mode"] == "block":
        st.error(r["answer"])
    elif r["mode"] in ("abstain", "halted"):
        st.warning(r["answer"])
    else:
        st.markdown(r["answer"])
    if r["sources"]:
        st.dataframe(pd.DataFrame(r["sources"])[["label", "doc_id", "section", "protocol_id", "batch_lot", "doc_type", "score"]]
                     .rename(columns={"score": "similarity"}), hide_index=True, width="stretch")
    t = r["timings_ms"]
    cols = st.columns(5)
    for col, (label, key) in zip(cols, [("Redaction", "redaction_ms"), ("Triage", "triage_ms"), ("Retrieval", "retrieval_ms"),
                                        ("Generation", "generation_ms"), ("Total", "total_ms")]):
        col.metric(f"{label} (ms)", f"{t.get(key, 0):.0f}")
    if r["mode"] not in ("block", "greeting", "clarify"):
        st.caption(f"⚠️ {r['disclaimer']}")
    if r["steps"]:
        with st.expander("Agent loop trace (bounded: max 5 iterations, circuit breaker after 2 identical failures)"):
            st.write("\n".join(r["steps"]))


with tab_chat:
    if not has_key:
        st.warning("OpenRouter API key is not set. LLM calls are halted; only rule-based triage and extractive "
                   "retrieval are available. Enter your key in the sidebar.")
    if pipeline is None or not pipeline.built:
        st.info("Load the synthetic corpus and click **Build / Rebuild Index** in the sidebar to enable document search.")
    for turn in st.session_state.chat:
        with st.chat_message("user"):
            st.markdown(turn["query_redacted"])
            st.caption("shown in redacted form; the raw text is never stored")
        with st.chat_message("assistant"):
            render_result(turn)
    prompt = st.chat_input("Ask about a protocol, SOP, batch deviation or safety log (e.g. 'Exclusion criteria in PRT-205?')")
    if prompt:
        orch = QueryOrchestrator(pipeline or RAGPipeline(), make_client(), triage_model, synth_model, audit_path=RUNTIME_AUDIT)
        with st.spinner("Triage -> retrieval -> grounded answer..."):
            st.session_state.chat.append(orch.handle(prompt).to_dict())
        st.rerun()
    if st.session_state.chat and st.button("Clear conversation"):
        st.session_state.chat = []
        st.rerun()

with tab_xray:
    if pipeline is None or not pipeline.built:
        st.info("Build the index first to inspect the 6 stages.")
    else:
        tr = st.session_state.build_trace or {}
        st.subheader("Developer inspector")
        d1, d2, d3, d4 = st.columns(4)
        s5 = pipeline.index.stats
        d1.metric("Index build time", f"{s5.get('build_ms', 0):.1f} ms")
        d2.metric("Index memory", f"{s5.get('memory_kb', 0):.1f} KB")
        d3.metric("Vectors x dim", f"{s5.get('vectors', 0)} x {s5.get('dim', 0)}")
        d4.metric("Index type", s5.get("type", "-"))
        st.json(s5.get("params", {}), expanded=False)
        if pipeline.index.kind == "hnsw":
            st.slider("efSearch (HNSW search breadth: higher = more accurate, slower)", 8, 512,
                      HNSW_EF_SEARCH_DEFAULT, key="ef_search")
        if tr.get("timings_ms"):
            st.bar_chart(pd.Series(tr["timings_ms"], name="ms"))

        st.subheader("Step-by-step trace")
        doc_ids = [d.doc_id for d in pipeline.documents] or sorted({c.doc_id for c in pipeline.chunks})
        sel = st.selectbox("Document", doc_ids)
        doc = next((d for d in pipeline.documents if d.doc_id == sel), None)
        chunks = [c for c in pipeline.chunks if c.doc_id == sel]

        with st.expander("Stage 1 - Normalized corpus text (watermarks stripped, PHI redacted)", expanded=True):
            s1 = tr.get("stage1", {})
            m1, m2, m3 = st.columns(3)
            m1.metric("Documents", s1.get("documents", len(pipeline.documents)))
            m2.metric("Noise lines removed", s1.get("noise_lines_removed", "-"))
            m3.metric("Redactions", sum(s1.get("redactions", {}).values()) if s1.get("redactions") else 0)
            if s1.get("redactions"):
                st.caption(f"Redactions by type (counts only): {s1['redactions']}")
            if doc:
                st.json(doc.metadata)
                st.code(doc.text[:3000], language="markdown")
        with st.expander(f"Stage 2 - Chunk boundaries ({tr.get('stage2', {}).get('strategy', '')})", expanded=True):
            s2 = tr.get("stage2", {})
            if s2:
                st.caption(f"{s2['chunks']} chunks | avg {s2['avg_tokens']} tokens | overlap {s2['overlap_ratio']:.1%} | "
                           f"atomic blocks intact {s2['atomic_blocks_intact']}/{s2['atomic_blocks_total']} | "
                           f"oversize atomic chunks {s2['oversize_atomic_chunks']}")
            for i, c in enumerate(chunks, 1):
                st.markdown(f"**Chunk {i}** `{c.chunk_id[:12]}` - section: *{c.section or '-'}* - {c.token_count} tokens"
                            + (" - ⚠️ oversize atomic block" if c.oversize else ""))
                st.code(c.text, language="markdown")
        with st.expander("Stage 3 - Token counts & dual representations"):
            st.json(tr.get("stage3", {}), expanded=False)
            st.dataframe(pd.DataFrame([{"chunk": c.chunk_id[:12], "tokens": c.token_count,
                                        "subword_ids (first 10)": str(c.subword_ids[:10]),
                                        "lexical tokens (first 12)": " ".join(c.lex_tokens[:12])} for c in chunks]),
                         hide_index=True, width="stretch")
        with st.expander("Stage 4 - Vector dimensions (L2-normalized, cached by chunk_hash)"):
            st.json(tr.get("stage4", {}), expanded=False)
            if chunks:
                v = pipeline.vectors[pipeline.pos[chunks[0].chunk_id]]
                st.caption(f"First chunk vector: dim={len(v)}, L2 norm={float((v @ v) ** 0.5):.6f}, head={[round(float(x), 4) for x in v[:8]]}")
        with st.expander("Stage 5 - Index search candidates", expanded=True):
            probe = st.text_input("Probe query", "shortness of breath reporting timeline", key="probe_q")
            flt1, flt2 = st.columns(2)
            f_proto = flt1.text_input("Filter: protocol_id (optional)", "")
            f_area = flt2.text_input("Filter: therapeutic_area (optional)", "")
            if st.button("Search index"):
                clean = redact(probe).text
                try:
                    st.session_state.probe = (clean, pipeline.retrieve(
                        clean, {"protocol_id": f_proto, "therapeutic_area": f_area}))
                except (MissingAPIKeyError, OpenRouterError) as exc:
                    st.session_state.probe = None
                    st.error(f"Search halted: {type(exc).__name__}. This embedding option needs a valid OpenRouter key.")
            if st.session_state.probe:
                clean, res = st.session_state.probe
                st.caption(f"Query sent (redacted): {clean}")
                st.caption(f"Query lexical tokens: {' '.join(res.query_tokens)}")
                st.write(f"**Abstained: {res.abstained}** {('(' + res.reason + ')') if res.reason else ''} | "
                         f"top similarity {res.top_score:.3f} vs threshold {res.threshold:.2f}")
                st.dataframe(pd.DataFrame([{
                    "rank": h.rank, "doc": h.payload.get("doc_id"), "section": h.payload.get("section"),
                    "cosine": round(h.score, 3), "fused_score": round(h.fused_score, 4),
                    "dense_rank": h.dense_rank, "bm25_rank": h.bm25_rank} for h in res.hits]),
                    hide_index=True, width="stretch")
                st.caption("Timings (ms): " + ", ".join(f"{k}={v:.1f}" for k, v in res.timings_ms.items()))
                st.session_state["_final_ids"] = [h.chunk_id for h in res.hits[:3]]
        with st.expander("Stage 6 - Final vector DB payload"):
            st.json(tr.get("stage6", {}), expanded=False)
            ids = st.session_state.get("_final_ids") or [c.chunk_id for c in chunks[:1]]
            payloads = pipeline.store.get_payloads(ids)
            st.caption(f"Backend: {pipeline.store.name} | stored chunks: {pipeline.store.count()}")
            st.json({k: {**v, "text": v.get("text", "")[:300] + "..."} for k, v in payloads.items()})

with tab_review:
    st.write("Scans the project against the rules in `.claude/skills/`, then injects synthetic clinical/API failures "
             "(missing key, diagnosis jailbreak, empty index, malformed batch ID, HTTP 429, ...) and reports root causes.")
    if st.button("Run Code-Review Agent Audit", type="primary"):
        with st.spinner("Running static audit and failure injection (offline, no real key or PHI used)..."):
            st.session_state.audit_report = CodeReviewAgent().run_all()
    rep = st.session_state.audit_report
    if rep:
        s = rep["summary"]
        m1, m2, m3 = st.columns(3)
        m1.metric("Checks", s["total"])
        m2.metric("Passed", s["passed"])
        m3.metric("Failed", s["failed"])
        (st.success if s["failed"] == 0 else st.error)("All audits passed" if s["failed"] == 0 else f"{s['failed']} check(s) failed")
        for title, rows in (("Static & compliance audit", rep["static"]), ("Synthetic failure & debug suite", rep["failures"])):
            st.subheader(title)
            st.dataframe(pd.DataFrame([{"status": "✅ PASS" if r["passed"] else "❌ FAIL", "check": r["name"],
                                        "skill": r["skill"], "result": r["detail"]} for r in rows]),
                         hide_index=True, width="stretch")
            for r in rows:
                if not r["passed"]:
                    with st.expander(f"Root-cause diagnostics: {r['name']}", expanded=True):
                        st.write(f"**Finding:** {r['detail']}")
                        st.write(f"**Likely root cause / fix:** {r['diagnosis']}")

with tab_audit:
    a1, a2 = st.columns(2)
    for col, title, path in ((a1, "Claude development audit (hooks/post_tool_audit.py)", DEV_AUDIT),
                             (a2, "Runtime query audit (hashes only, no text)", RUNTIME_AUDIT)):
        with col:
            st.subheader(title)
            entries = read_entries(path)
            ok, msg = verify_chain(path)
            (st.success if ok else st.error)(f"SHA-256 hash chain: {msg} ({len(entries)} entries)")
            if entries:
                df = pd.DataFrame(entries)
                df["hash"] = df["hash"].str[:12]
                df = df.drop(columns=[c for c in ("prev_hash",) if c in df.columns])
                st.dataframe(df.iloc[::-1], hide_index=True, width="stretch")
    st.subheader("OpenRouter token / cost telemetry (this session, metadata only)")
    tel = st.session_state.telemetry
    if tel:
        df = pd.DataFrame(tel)
        t1, t2, t3, t4 = st.columns(4)
        t1.metric("API calls", len(df))
        t2.metric("Total tokens", int(df["total_tokens"].sum()))
        t3.metric("Cost (USD)", f"${df['cost_usd'].sum():.5f}")
        t4.metric("Avg latency (ms)", f"{df['latency_ms'].mean():.0f}")
        st.dataframe(df.iloc[::-1], hide_index=True, width="stretch")
    else:
        st.caption("No OpenRouter calls yet in this session.")
    st.caption(f"Disclaimer appended to grounded answers: {DISCLAIMER}")
