"""Run all three engines over the eval set and aggregate the 4 KPIs, split by query type."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import pandas as pd

from .config import AREA_DIRS, HyperParams
from .index import KnowledgeIndex
from .ingest import load_dir
from .metrics import entity_resolution_accuracy, faithfulness, retrieval_context_recall
from .pipelines import ENGINES

ROOT = Path(__file__).resolve().parent.parent


def build_default_index(params: HyperParams | None = None) -> KnowledgeIndex:
    docs = []
    for area, d in AREA_DIRS.items():
        docs += load_dir(ROOT / "data" / d, area)
    return KnowledgeIndex.build(docs, params)


def load_eval() -> dict:
    return json.loads((ROOT / "eval" / "eval_set.json").read_text())


def run_benchmark(ix: KnowledgeIndex, params: HyperParams | None = None, engines: list[str] | None = None,
                  graph_kwargs: dict | None = None, scope: bool = False) -> tuple[pd.DataFrame, dict]:
    ev = load_eval()
    rows = []
    for q in ev["questions"]:
        for name in engines or list(ENGINES):
            kw = dict(graph_kwargs or {}) if name == "Graph RAG" else {}
            kw["scope"] = scope
            r = ENGINES[name](ix, q["q"], q["area"], params, **kw)
            rows.append({"id": q["id"], "type": q["type"], "engine": name,
                         "RCR": retrieval_context_recall(r, q["facts"]),
                         "Faithfulness": faithfulness(r),
                         "Latency_ms": r.latency_ms, **{f"t_{k}": v for k, v in r.timings_ms.items()}})
    df = pd.DataFrame(rows)
    er = entity_resolution_accuracy(ix, ev["gold_links"], ev["alias_tests"])
    return df, er


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    return df.groupby("engine")[["RCR", "Faithfulness", "Latency_ms"]].mean().round(3)


def by_type(df: pd.DataFrame) -> pd.DataFrame:
    return df.pivot_table(index="type", columns="engine", values="RCR", aggfunc="mean").round(3)
