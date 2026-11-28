"""PwC India Advisory - Standard vs HyDE vs Graph RAG benchmark (Streamlit, 5 tabs).

Run:  streamlit run app.py
"""
from __future__ import annotations

import math

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from rag.benchmark import build_default_index, by_type, run_benchmark, summarize, load_eval
from rag.config import AREA_DIRS, PRACTICE_AREAS, SPEC_BENCHMARK, HyperParams
from rag.chunking import chunk_docs
from rag.index import KnowledgeIndex
from rag.ingest import load_bytes
from rag.llm import llm_available, provider
from rag.metrics import entity_resolution_accuracy, faithfulness, retrieval_context_recall
from rag.pipelines import ENGINES, GRAPH_NODES

st.set_page_config(page_title="PwC India | RAG Benchmark", layout="wide")


# ---------------------------------------------------------------- session state
def S(key, default):
    if key not in st.session_state:
        st.session_state[key] = default
    return st.session_state[key]


S("params", HyperParams())
S("uploads", [])          # extra Doc objects
S("history", [])          # chat
S("telemetry", [])        # last results per engine
S("graph_nodes_on", None)
S("workflow_on", {n: True for n in GRAPH_NODES})


@st.cache_resource(show_spinner="Building dual index (vector + knowledge graph)…")
def get_index(params_tuple: tuple, upload_sig: tuple):
    p = HyperParams(*params_tuple)
    ix = build_default_index(p)
    if st.session_state["uploads"]:
        from rag.benchmark import ROOT
        from rag.ingest import load_dir
        docs = []
        for area, d in AREA_DIRS.items():
            docs += load_dir(ROOT / "data" / d, area)
        ix = KnowledgeIndex.build(docs + st.session_state["uploads"], p)
    return ix


p: HyperParams = st.session_state["params"]
ptuple = (p.chunk_size, p.chunk_overlap, p.hyde_n, p.hop_radius, p.rrf_k, p.top_k)
ix = get_index(ptuple, tuple(d.source for d in st.session_state["uploads"]))

# ---------------------------------------------------------------- header / sidebar
st.title("PwC India Advisory — Standard vs HyDE vs Graph RAG")
st.caption("LangChain + LangGraph • domain-grounded QA across Tax, Risk Advisory and Deal Services • "
           "sample corpus is **synthetic** (not real law/regulation)")
with st.sidebar:
    st.subheader("Runtime")
    st.write("LLM:", f"✅ {provider()}" if llm_available() else "⚠️ offline extractive mode (no API key)")
    scope = st.checkbox("Scope retrieval to selected practice area", value=True,
                        help="Off = search the whole corpus (harder; cross-domain distractors included).")
    st.write("Embedder:", ix.build_stats["embedder"])
    st.write(f"Index: {ix.build_stats['chunks']} chunks • {ix.build_stats['entities']} entities • "
             f"{ix.build_stats['relations']} relations")

tabs = st.tabs(["1 · Ingest & Chat", "2 · Knowledge Graph", "3 · LangGraph Workflow", "4 · Hyperparameters & KPIs",
                "5 · Comparative Benchmark"])

# ================================================================ TAB 1
with tabs[0]:
    c1, c2, c3 = st.columns([2, 2, 3])
    area = c1.selectbox("Practice Area", list(PRACTICE_AREAS))
    engine = c2.selectbox("RAG Engine", list(ENGINES), index=2)
    c3.info(f"**Guardrail:** {PRACTICE_AREAS[area]['guardrail']}")
    files = st.file_uploader("Drag & drop PDF / DOCX / TXT / JSON / CSV", accept_multiple_files=True,
                             type=["pdf", "docx", "txt", "md", "json", "csv"])
    if files and st.button("Ingest uploaded files into the index"):
        known = {d.source for d in st.session_state["uploads"]}
        for f in files:
            if f.name not in known:
                try:
                    st.session_state["uploads"] += load_bytes(f.getvalue(), f.name, area)
                except Exception as e:  # noqa: BLE001
                    st.error(f"{f.name}: {e}")
        st.rerun()
    if st.session_state["uploads"]:
        st.caption("Uploaded: " + ", ".join(sorted({d.source for d in st.session_state['uploads']})))

    for m in st.session_state["history"]:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m.get("sources"):
                with st.expander("Sources & trace"):
                    st.write("Trace:", " → ".join(m["trace"]))
                    for i, c in enumerate(m["sources"], 1):
                        st.markdown(f"**[S{i}]** `{c['source']}` (score {c['score']})")
                        st.text(c["text"])

    q = st.chat_input("Ask a regulatory / compliance / deal question…")
    if q:
        st.session_state["history"].append({"role": "user", "content": q})
        kw = {"scope": scope}
        if engine == "Graph RAG":
            kw["enabled"] = st.session_state["workflow_on"]
            sel = st.session_state.get("kg_selected_nodes")
            if sel:
                kw["allowed_nodes"] = set(sel)
        with st.spinner(f"Running {engine}…"):
            r = ENGINES[engine](ix, q, area, p, **kw)
        st.session_state["history"].append({"role": "assistant", "content": r.answer, "sources": r.contexts,
                                            "trace": r.trace})
        st.session_state["telemetry"] = [r] + [x for x in st.session_state["telemetry"] if x.engine != r.engine]
        st.rerun()

# ================================================================ TAB 2
with tabs[1]:
    st.markdown("**3D spherical knowledge graph.** Pick nodes below to restrict Graph-RAG retrieval to that sub-graph "
                "(empty selection = whole graph). Node colour = hop distance from entities in your last query.")
    G = ix.graph
    nodes = sorted(G.nodes, key=lambda n: -G.degree(n))
    cc1, cc2 = st.columns([3, 1])
    with cc2:
        top_n = st.slider("Max nodes shown", 10, max(10, len(nodes)), min(60, len(nodes)))
        shown = nodes[:top_n]
        sel = st.multiselect("Active nodes (retrieval filter)", shown, key="kg_selected_nodes")
        hide_rel = st.multiselect("Hide relation types", sorted({d["rel"] for *_, d in G.edges(data=True)}))
    # fibonacci sphere layout, nodes ordered by degree so hubs get spread across the sphere
    n = len(shown)
    pos = {}
    for i, nd in enumerate(shown):
        y = 1 - 2 * (i + 0.5) / n
        r = math.sqrt(1 - y * y)
        th = math.pi * (1 + 5 ** 0.5) * i
        pos[nd] = (r * math.cos(th), y, r * math.sin(th))
    last = st.session_state["telemetry"][0] if st.session_state["telemetry"] else None
    hopd = (last.extra.get("hop_dist", {}) if last and last.engine == "Graph RAG" else {})
    ex, ey, ez = [], [], []
    for u, v, d in G.edges(data=True):
        if u in pos and v in pos and d["rel"] not in hide_rel:
            if sel and not (u in sel and v in sel):
                continue
            ex += [pos[u][0], pos[v][0], None]; ey += [pos[u][1], pos[v][1], None]; ez += [pos[u][2], pos[v][2], None]
    colour = [(0 if hopd.get(nd) == 0 else 1 if hopd.get(nd) == 1 else 2 if hopd.get(nd) == 2 else 3) for nd in shown]
    fig = go.Figure([
        go.Scatter3d(x=ex, y=ey, z=ez, mode="lines", line=dict(width=1, color="#9aa5b1"), hoverinfo="none", name="relations"),
        go.Scatter3d(x=[pos[a][0] for a in shown], y=[pos[a][1] for a in shown], z=[pos[a][2] for a in shown],
                     mode="markers+text", text=[a if G.degree(a) > 3 or a in sel else "" for a in shown],
                     textposition="top center", hovertext=[f"{a}<br>degree {G.degree(a)}" for a in shown], hoverinfo="text",
                     marker=dict(size=[9 if a in sel else 6 for a in shown], color=colour,
                                 colorscale=[[0, "#d04a02"], [0.34, "#eb8c00"], [0.67, "#295477"], [1, "#a0a0a0"]],
                                 cmin=0, cmax=3, line=dict(width=2, color=["black" if a in sel else "rgba(0,0,0,0)" for a in shown])))])
    fig.update_layout(height=650, margin=dict(l=0, r=0, t=0, b=0), showlegend=False,
                      scene=dict(xaxis=dict(visible=False), yaxis=dict(visible=False), zaxis=dict(visible=False)))
    cc1.plotly_chart(fig, width="stretch")
    with st.expander("Edge list (entity → relation → entity)"):
        st.dataframe(pd.DataFrame([(u, d["rel"], v, d["chunk"]) for u, v, d in G.edges(data=True)],
                                  columns=["head", "relation", "tail", "evidence chunk"]), width="stretch")

# ================================================================ TAB 3
with tabs[2]:
    st.markdown("**LangGraph execution DAG.** Toggle nodes to test pipeline variations; applies to Graph RAG runs in "
                "Tab 1 and to the benchmark in Tab 5. A disabled node is a pass-through.")
    cols = st.columns(len(GRAPH_NODES))
    for c, nme in zip(cols, GRAPH_NODES):
        st.session_state["workflow_on"][nme] = c.toggle(nme.replace("_", " ").title(),
                                                        value=st.session_state["workflow_on"][nme], key=f"tog_{nme}")
    on = st.session_state["workflow_on"]
    dot = ["digraph G { rankdir=LR; node [shape=box style=\"rounded,filled\" fontname=Helvetica];"]
    for nme in GRAPH_NODES:
        dot.append(f'{nme} [label="{nme.replace("_", " ").title()}" fillcolor="{"#eb8c00" if on[nme] else "#dddddd"}" '
                   f'fontcolor="{"black" if on[nme] else "#888888"}"];')
    dot.append('widen [label="Widen hop radius\\n(k+1)" shape=ellipse fillcolor="#295477" fontcolor=white];')
    for a, b in zip(GRAPH_NODES, GRAPH_NODES[1:]):
        if a == "rerank":
            dot.append('rerank -> synthesis [label="≥2 contexts"];')
            dot.append('rerank -> widen [label="<2 contexts (once)" style=dashed];')
            dot.append("widen -> hybrid_search [style=dashed];")
        else:
            dot.append(f"{a} -> {b};")
    dot.append("}")
    st.graphviz_chart("\n".join(dot))
    if st.session_state["telemetry"]:
        g = [r for r in st.session_state["telemetry"] if r.engine == "Graph RAG"]
        if g:
            st.write("Last Graph RAG trace:", " → ".join(g[0].trace))

# ================================================================ TAB 4
with tabs[3]:
    st.subheader("Hyperparameters")
    h1, h2, h3, h4 = st.columns(4)
    new = HyperParams(
        chunk_size=h1.number_input("Chunk size (tokens)", 100, 2000, p.chunk_size, 50),
        chunk_overlap=h1.number_input("Chunk overlap (tokens)", 0, 400, p.chunk_overlap, 10),
        hyde_n=h2.number_input("Multi-HyDE passages N", 1, 6, p.hyde_n),
        hop_radius=h3.number_input("Graph hop radius k", 1, 4, p.hop_radius),
        rrf_k=h4.number_input("RRF constant α", 1, 200, p.rrf_k),
        top_k=h4.number_input("Final contexts (top-k)", 1, 10, p.top_k),
    )
    if new != p and st.button("Apply & rebuild index"):
        st.session_state["params"] = new
        st.rerun()
    st.subheader("KPI telemetry (last query per engine)")
    tel = st.session_state["telemetry"]
    if not tel:
        st.info("Ask a question in Tab 1 to populate live KPIs.")
    else:
        ev = load_eval()
        match = {x["q"]: x for x in ev["questions"]}
        rows = []
        for r in tel:
            facts = match.get(r.query, {}).get("facts")
            rows.append({"Engine": r.engine,
                         "Retrieval Context Recall": retrieval_context_recall(r, facts) if facts else None,
                         "Faithfulness": faithfulness(r),
                         "Latency (ms)": r.latency_ms, **{f"· {k}": v for k, v in r.timings_ms.items()}})
        st.dataframe(pd.DataFrame(rows), width="stretch")
        st.caption("RCR needs ground-truth facts, so it is only shown for questions from the eval set.")
    er = entity_resolution_accuracy(ix, load_eval()["gold_links"], load_eval()["alias_tests"])
    k1, k2, k3 = st.columns(3)
    k1.metric("Entity-Relation Resolution (combined)", er["combined"])
    k2.metric("Alias normalisation", er["alias_accuracy"])
    k3.metric("Cross-doc link accuracy", er["link_accuracy"])

# ================================================================ TAB 5
with tabs[4]:
    st.markdown("Runs the 10-question eval set (keyword / multi-hop / vocabulary-mismatch) through all three engines "
                "with the current hyperparameters and workflow toggles.")
    if st.button("▶ Run live benchmark", type="primary"):
        with st.spinner("Benchmarking…"):
            df, er = run_benchmark(ix, p, graph_kwargs={"enabled": st.session_state["workflow_on"]}, scope=scope)
        st.session_state["bench"] = (df, er)
    if "bench" in st.session_state:
        df, er = st.session_state["bench"]
        st.subheader("Measured KPIs (mean over eval set)")
        st.dataframe(summarize(df), width="stretch")
        st.subheader("Retrieval Context Recall by query type")
        st.dataframe(by_type(df), width="stretch")
        fig = go.Figure([go.Bar(name=e, x=["RCR", "Faithfulness"], y=[summarize(df).loc[e, "RCR"], summarize(df).loc[e, "Faithfulness"]])
                         for e in ENGINES])
        fig.update_layout(barmode="group", height=320, yaxis_range=[0, 1])
        st.plotly_chart(fig, width="stretch")
        st.caption(f"Entity-relation resolution accuracy (graph-level, engine-independent): {er}")
        st.warning("Small synthetic corpus + offline lexical embedder: use these numbers to compare *relative* behaviour only. "
                   "Re-run with ANTHROPIC_API_KEY and bge-large-en-v1.5 (pip install sentence-transformers) on your real corpus for "
                   "publishable figures. Faithfulness is a lexical-grounding proxy.")
    st.subheader("Reference matrix from the architecture spec (design expectations, not measurements)")
    spec = pd.DataFrame(SPEC_BENCHMARK, index=["Standard Vector RAG", "Multi-Hypothesis HyDE RAG", "Graph RAG (LangGraph)"]).T
    st.dataframe(spec, width="stretch")
