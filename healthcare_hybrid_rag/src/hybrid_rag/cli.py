"""CLI: ingest | ask | search."""
from __future__ import annotations
import argparse, json
from pathlib import Path
from .config import load_config


def main(argv=None):
    ap = argparse.ArgumentParser(prog="hybrid_rag")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("ingest"); p.add_argument("raw_dir", nargs="?", default="data/raw")
    p = sub.add_parser("search"); p.add_argument("query"); p.add_argument("--mode", default="hybrid_rerank")
    p = sub.add_parser("ask"); p.add_argument("question")
    a = ap.parse_args(argv)
    cfg = load_config()
    if a.cmd == "ingest":
        from .ingest import ingest
        r = ingest(Path(a.raw_dir), cfg)
        print(json.dumps(r, indent=2))
        ok = r["chunks"] == r["chroma_count"] == r["bm25_count"]
        print("COUNTS MATCH" if ok else "COUNT MISMATCH")
        raise SystemExit(0 if ok else 1)
    from .pipeline import RagPipeline
    pl = RagPipeline(cfg)
    if a.cmd == "search":
        for e in pl.retrieve(a.query, a.mode)["evidence"]:
            print(f"{e['id']:28} dense={e['dense_rank']} bm25={e['bm25_rank']} rerank={e['rerank_score']}")
    else:
        for ev in pl.ask_stream(a.question):
            if ev["type"] == "token":
                print(ev["text"], end="", flush=True)
            elif ev["type"] in ("emergency", "refusal", "abstain", "error"):
                print(f"[{ev['type'].upper()}] {ev['message']}")
            elif ev["type"] == "done":
                print("\n", ev.get("disclaimer", ""))


if __name__ == "__main__":
    main()
