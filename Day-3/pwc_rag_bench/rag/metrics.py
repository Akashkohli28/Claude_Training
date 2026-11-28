"""The 4 KPIs: Retrieval Context Recall, Faithfulness, Entity-Relation Resolution Accuracy, Latency."""
from __future__ import annotations

import re

import networkx as nx

from .entities import canon
from .index import KnowledgeIndex, tokenize
from .pipelines import RAGResult, STOP


def retrieval_context_recall(result: RAGResult, facts: list[str]) -> float:
    """% of ground-truth facts (phrases) present in the retrieved chunks."""
    if not facts:
        return 1.0
    blob = " ".join(c["text"] for c in result.contexts).lower()
    return sum(f.lower() in blob for f in facts) / len(facts)


def faithfulness(result: RAGResult, threshold: float = 0.6) -> float:
    """Ratio of answer claims supported by the retrieved sources (0..1).

    A claim = a bullet/sentence of the answer carrying content words. It is supported when >= threshold of its
    content words occur in the source(s) it cites ([S#]) — or in any retrieved source if it cites none.
    Lexical-grounding proxy; swap in an LLM judge for production audits."""
    claims = []
    for line in re.split(r"\n|(?<=[.!?])\s+", result.answer):
        line = line.strip(" -*#>")
        if len(line) < 25 or "→" in line or line.lower().startswith(("gaps", "answer", "entity relations", "(offline")):
            continue
        claims.append(line)
    if not claims:
        return 1.0 if "no supporting" in result.answer.lower() else 0.0
    ok = 0
    for cl in claims:
        cited = [int(i) - 1 for i in re.findall(r"\[S(\d+)\]", cl)]
        pool = [result.contexts[i]["text"] for i in cited if 0 <= i < len(result.contexts)] or [c["text"] for c in result.contexts]
        src = set(tokenize(" ".join(pool)))
        words = [w for w in tokenize(re.sub(r"\[S\d+\]", "", cl)) if w not in STOP and len(w) > 2]
        if words and sum(w in src for w in words) / len(words) >= threshold:
            ok += 1
    return round(ok / len(claims), 3)


def entity_resolution_accuracy(ix: KnowledgeIndex, gold_links: list, alias_tests: list, max_len: int = 2) -> dict:
    """(a) alias normalisation accuracy; (b) cross-document link accuracy (path <= max_len in the graph)."""
    alias_ok = sum(canon(a) == c for a, c in alias_tests) / max(1, len(alias_tests))
    ug = ix.graph.to_undirected()
    link_ok = 0
    for h, t in gold_links:
        try:
            link_ok += h in ug and t in ug and nx.shortest_path_length(ug, h, t) <= max_len
        except nx.NetworkXNoPath:
            pass
    link = link_ok / max(1, len(gold_links))
    return {"alias_accuracy": round(alias_ok, 3), "link_accuracy": round(link, 3),
            "combined": round((alias_ok + link) / 2, 3)}
