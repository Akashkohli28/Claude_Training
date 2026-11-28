"""Standard RAG, Multi-HyDE RAG and Graph RAG (LangGraph) sharing one CO-STAR synthesis step."""
from __future__ import annotations

import json
import math
import re
import time
from dataclasses import dataclass, field
from typing import Any, TypedDict

from langgraph.graph import END, StateGraph

from .config import HyperParams, system_prompt
from .entities import ALIASES, extract_entities
from .index import KnowledgeIndex, tokenize
from .llm import invoke, llm_available

STOP = set("the a an of to in and or for on is are be by with as at that this it from which what who how under shall may any".split())

GRAPH_NODES = ["query_expansion", "hybrid_search", "rrf_fusion", "rerank", "synthesis"]


@dataclass
class RAGResult:
    engine: str
    query: str
    answer: str
    contexts: list[dict] = field(default_factory=list)      # [{id, source, text, score}]
    timings_ms: dict = field(default_factory=dict)
    trace: list[str] = field(default_factory=list)
    graph_edges: list[tuple] = field(default_factory=list)
    extra: dict = field(default_factory=dict)

    @property
    def latency_ms(self) -> float:
        return round(sum(self.timings_ms.values()), 1)


def rrf(rank_lists: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    s: dict[str, float] = {}
    for rl in rank_lists:
        for r, cid in enumerate(rl, 1):
            s[cid] = s.get(cid, 0.0) + 1.0 / (k + r)
    return sorted(s.items(), key=lambda x: -x[1])


def _content(t: str) -> set[str]:
    return {w for w in tokenize(t) if w not in STOP and len(w) > 2}


def area_ids(ix: KnowledgeIndex, area: str, scope: bool) -> set[str] | None:
    """Chunk ids belonging to the practice area (None = no scoping)."""
    if not scope:
        return None
    ids = {c.id for c in ix.chunks if c.practice_area == area}
    return ids or None


def _ctx(ix: KnowledgeIndex, ids: list[tuple[str, float]], n: int) -> list[dict]:
    return [{"id": i, "source": ix.by_id[i].source, "text": ix.by_id[i].text, "score": round(s, 4)}
            for i, s in ids[:n] if i in ix.by_id]


# ------------------------------------------------------------------------------------------------
# Synthesis (shared)
# ------------------------------------------------------------------------------------------------
def synthesize(query: str, area: str, contexts: list[dict], graph_edges: list[tuple] | None = None) -> str:
    sources = "\n\n".join(f"[S{i}] ({c['source']})\n{c['text']}" for i, c in enumerate(contexts, 1))
    rel = ""
    if graph_edges:
        rel = "\n\nKNOWLEDGE-GRAPH RELATIONS (entity -relation-> entity):\n" + "\n".join(
            f"- {h} -{r}-> {t}" for h, r, t in graph_edges[:25])
    out = invoke(system_prompt(area), f"SOURCES:\n{sources}{rel}\n\nQUESTION: {query}")
    if out:
        return out
    return _extractive_answer(query, contexts, graph_edges)


def _extractive_answer(query: str, contexts: list[dict], graph_edges) -> str:
    """Offline fallback: cite the best-matching sentences. Everything stated is verbatim from sources."""
    q = _content(query) | {w for e in extract_entities(query) for w in _content(e)}
    scored = []
    for i, c in enumerate(contexts, 1):
        for sent in re.split(r"(?<=[.;])\s+|\n", c["text"]):
            s = len(_content(sent) & q)
            if s and len(sent) > 25:
                scored.append((s, i, sent.strip()))
    scored.sort(key=lambda x: (-x[0], x[1]))
    seen, lines = set(), []
    for s, i, sent in scored:
        if sent in seen:
            continue
        seen.add(sent)
        lines.append(f"- {sent} [S{i}]")
        if len(lines) >= 5:
            break
    if not lines:
        return "### Answer\nNo supporting statement found in the indexed corpus.\n\n### Gaps\nThe sources do not address this question."
    md = "### Answer\n" + "\n".join(lines)
    if graph_edges:
        md += "\n\n### Entity relations traversed\n" + "\n".join(f"- {h} → *{r}* → {t}" for h, r, t in graph_edges[:8])
    covered = {w for _, _, s in scored[:5] for w in _content(s)}
    miss = sorted(q - covered)
    md += "\n\n### Gaps\n" + (f"No source text found for: {', '.join(miss[:6])}." if miss else "None identified within the retrieved sources.")
    md += "\n\n*(offline extractive mode — set ANTHROPIC_API_KEY for generative synthesis)*"
    return md


# ------------------------------------------------------------------------------------------------
# 1. Standard RAG
# ------------------------------------------------------------------------------------------------
def standard_rag(ix: KnowledgeIndex, query: str, area: str, p: HyperParams | None = None, scope: bool = False) -> RAGResult:
    p = p or ix.params
    T: dict[str, float] = {}
    t = time.perf_counter()
    hits = ix.vector_search(query, p.top_k, area_ids(ix, area, scope))
    T["retrieval"] = (time.perf_counter() - t) * 1000
    ctx = _ctx(ix, hits, p.top_k)
    t = time.perf_counter()
    ans = synthesize(query, area, ctx)
    T["llm"] = (time.perf_counter() - t) * 1000
    return RAGResult("Standard RAG", query, ans, ctx, {k: round(v, 1) for k, v in T.items()},
                     ["vector top-k", "synthesis"])


# ------------------------------------------------------------------------------------------------
# 2. Multi-HyDE RAG
# ------------------------------------------------------------------------------------------------
ANGLES = ["statutory provision and exact section/rule wording",
          "penalties, consequences and enforcement",
          "procedure, compliance steps and obligations of the parties"]


def _hyde_passages(query: str, area: str, n: int) -> list[str]:
    angles = (ANGLES * 3)[:n]
    prompt = (f"Write {n} short hypothetical passages (3-4 sentences each) in formal regulatory/legal language that "
              f"would answer the question, each from a different angle: {angles}. Use precise domain terminology. "
              f'Return JSON {{"passages": [str, ...]}} only.\n\nQUESTION: {query}')
    out = invoke(system_prompt(area), prompt)
    if out:
        try:
            m = re.search(r"\{.*\}", out, re.S)
            ps = json.loads(m.group(0))["passages"]
            if ps:
                return [str(x) for x in ps][:n]
        except Exception:
            pass
    # offline: lexicon-based synthetic passages (adds domain synonyms / canonical terms)
    ents = extract_entities(query)
    terms = []
    for e in ents:
        terms += ALIASES.get(e, [e])[:3]
    base = f"{query} {' '.join(dict.fromkeys(terms))}"
    ang_kw = {ANGLES[0]: "provision section rule notification states defines provides",
              ANGLES[1]: "penalty penalties fine non-compliance liable consequence enforcement",
              ANGLES[2]: "procedure shall must submit file report obligation requirement compliance"}
    return [f"{base}. Regarding {a}: {ang_kw[a]}." for a in angles]


def hyde_rag(ix: KnowledgeIndex, query: str, area: str, p: HyperParams | None = None, scope: bool = False) -> RAGResult:
    p = p or ix.params
    T: dict[str, float] = {}
    t = time.perf_counter()
    passages = _hyde_passages(query, area, p.hyde_n)
    T["hyde_generation"] = (time.perf_counter() - t) * 1000
    t = time.perf_counter()
    al = area_ids(ix, area, scope)
    lists = [[i for i, _ in ix.vector_search(q, 10, al)] for q in [query] + passages]
    fused = rrf(lists, p.rrf_k)
    T["retrieval"] = (time.perf_counter() - t) * 1000
    ctx = _ctx(ix, fused, p.top_k)
    t = time.perf_counter()
    ans = synthesize(query, area, ctx)
    T["llm"] = (time.perf_counter() - t) * 1000
    return RAGResult("HyDE RAG", query, ans, ctx, {k: round(v, 1) for k, v in T.items()},
                     [f"HyDE x{len(passages)}", "vector search per passage", "RRF", "synthesis"],
                     extra={"hyde_passages": passages})


# ------------------------------------------------------------------------------------------------
# 3. Graph RAG on LangGraph:  Query Expansion -> Hybrid Vector/Graph Search -> RRF -> Rerank -> Synthesis
# ------------------------------------------------------------------------------------------------
class GState(TypedDict, total=False):
    query: str
    area: str
    enabled: dict
    hops: int
    attempt: int
    seeds: list
    expanded_query: str
    vec: list
    bm25: list
    graph_list: list
    dist: dict
    edges: list
    fused: list
    ranked: list
    contexts: list
    answer: str
    timings: dict
    trace: list


def _tick(state: GState, name: str, t0: float) -> dict:
    tm = dict(state.get("timings", {}))
    tm[name] = round(tm.get(name, 0) + (time.perf_counter() - t0) * 1000, 1)
    return tm


def build_graph_workflow(ix: KnowledgeIndex, p: HyperParams, allowed_nodes=None, allowed_edges=None, allowed_chunks=None):
    """Compile the LangGraph. Nodes can be disabled via state['enabled'][node]=False (pass-through)."""

    def on(state, n):
        return state.get("enabled", {}).get(n, True)

    def query_expansion(state: GState):
        t0 = time.perf_counter()
        tr = state.get("trace", []) + ["query_expansion"]
        if not on(state, "query_expansion"):
            return {"seeds": [], "expanded_query": state["query"], "trace": tr[:-1] + ["query_expansion (skipped)"]}
        seeds = ix.link_entities(state["query"])
        extra = []
        for s in seeds:
            extra += ALIASES.get(s, [])[:3]
        return {"seeds": seeds, "expanded_query": state["query"] + " " + " ".join(dict.fromkeys(extra)),
                "timings": _tick(state, "query_expansion", t0), "trace": tr, "hops": state.get("hops", p.hop_radius)}

    def hybrid_search(state: GState):
        t0 = time.perf_counter()
        eq = state["expanded_query"]
        vec = [i for i, _ in ix.vector_search(eq, 10, allowed_chunks)]
        bm = [i for i, _ in ix.bm25_search(eq, 10, allowed_chunks)]
        graph_list, dist, edges = [], {}, []
        if state.get("seeds"):
            dist, edges = ix.expand(state["seeds"], state.get("hops", p.hop_radius), allowed_nodes, allowed_edges)
            if allowed_chunks is not None:  # drop edges whose only evidence lies outside the practice-area scope
                edges = [e for e in edges if ix.edge_chunks(e[0], e[2]) & allowed_chunks]
            score: dict[str, float] = {}
            for n, h in dist.items():
                # hub entities (e.g. "Penalty") link unrelated documents: down-weight by how many chunks mention them
                w = 1.0 / ((1 + h) * math.log(2 + len(ix.entity_chunks.get(n, ()))))
                for c in ix.entity_chunks.get(n, ()):
                    if allowed_chunks is None or c in allowed_chunks:
                        score[c] = score.get(c, 0) + w
            for h_, r_, t_ in edges:  # chunks that evidence a traversed edge get a boost
                for c in ix.edge_chunks(h_, t_):
                    if allowed_chunks is None or c in allowed_chunks:
                        score[c] = score.get(c, 0) + 0.75
            # prefer chunks that also match the query lexically/semantically
            qv = set(vec) | set(bm)
            for c in score:
                if c in qv:
                    score[c] += 0.5
            graph_list = [c for c, _ in sorted(score.items(), key=lambda x: -x[1])][:10]
        return {"vec": vec, "bm25": bm, "graph_list": graph_list, "dist": dist, "edges": edges,
                "timings": _tick(state, "hybrid_search", t0), "trace": state["trace"] + [f"hybrid_search(k={state.get('hops', p.hop_radius)})"]}

    def rrf_fusion(state: GState):
        t0 = time.perf_counter()
        if on(state, "rrf_fusion"):
            fused = rrf([state["vec"], state["bm25"], state["graph_list"]], p.rrf_k)
            tr = "rrf_fusion"
        else:  # no fusion: vector list only
            fused = [(i, 1.0 / (r + 1)) for r, i in enumerate(state["vec"])]
            tr = "rrf_fusion (skipped → vector only)"
        return {"fused": fused, "timings": _tick(state, "rrf_fusion", t0), "trace": state["trace"] + [tr]}

    def rerank(state: GState):
        t0 = time.perf_counter()
        fused = state["fused"][:15]
        if on(state, "rerank"):
            q = _content(state["query"]) | {w for s in state.get("seeds", []) for w in _content(s)}
            rr = []
            for cid, s in fused:
                ct = _content(ix.by_id[cid].text)
                ent_hit = len(set(ix.chunk_entities.get(cid, [])) & set(state.get("dist", {})))
                rr.append((cid, s * 20 + len(ct & q) / (len(q) or 1) + 0.15 * ent_hit))
            fused = sorted(rr, key=lambda x: -x[1])
            tr = "rerank"
        else:
            tr = "rerank (skipped)"
        return {"ranked": fused, "contexts": _ctx(ix, fused, p.top_k),
                "timings": _tick(state, "rerank", t0), "trace": state["trace"] + [tr]}

    def retry_gate(state: GState):
        # cyclic edge: too little evidence and graph traversal enabled -> widen hop radius once and re-search
        if state.get("attempt", 0) < 1 and len(state["contexts"]) < 2 and state.get("seeds"):
            return "widen"
        return "go"

    def widen(state: GState):
        return {"hops": state.get("hops", p.hop_radius) + 1, "attempt": state.get("attempt", 0) + 1,
                "trace": state["trace"] + ["↻ widen hop radius"]}

    def synthesis(state: GState):
        t0 = time.perf_counter()
        edges = state.get("edges", [])
        ans = synthesize(state["query"], state["area"], state["contexts"], edges)
        return {"answer": ans, "timings": _tick(state, "llm", t0), "trace": state["trace"] + ["synthesis"]}

    g = StateGraph(GState)
    g.add_node("query_expansion", query_expansion)
    g.add_node("hybrid_search", hybrid_search)
    g.add_node("rrf_fusion", rrf_fusion)
    g.add_node("rerank", rerank)
    g.add_node("widen", widen)
    g.add_node("synthesis", synthesis)
    g.set_entry_point("query_expansion")
    g.add_edge("query_expansion", "hybrid_search")
    g.add_edge("hybrid_search", "rrf_fusion")
    g.add_edge("rrf_fusion", "rerank")
    g.add_conditional_edges("rerank", retry_gate, {"widen": "widen", "go": "synthesis"})
    g.add_edge("widen", "hybrid_search")
    g.add_edge("synthesis", END)
    return g.compile()


def graph_rag(ix: KnowledgeIndex, query: str, area: str, p: HyperParams | None = None,
              enabled: dict | None = None, allowed_nodes: set | None = None, allowed_edges: set | None = None,
              scope: bool = False) -> RAGResult:
    p = p or ix.params
    wf = build_graph_workflow(ix, p, allowed_nodes, allowed_edges, area_ids(ix, area, scope))
    st = wf.invoke({"query": query, "area": area, "enabled": enabled or {}, "hops": p.hop_radius,
                    "attempt": 0, "timings": {}, "trace": []})
    return RAGResult("Graph RAG", query, st["answer"], st["contexts"], st["timings"], st["trace"],
                     graph_edges=st.get("edges", []),
                     extra={"seeds": st.get("seeds", []), "hop_dist": st.get("dist", {})})


ENGINES = {"Standard RAG": standard_rag, "HyDE RAG": hyde_rag, "Graph RAG": graph_rag}
