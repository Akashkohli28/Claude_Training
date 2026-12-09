#!/usr/bin/env python3
"""CLI entry point.

  python main.py test            # run the 12 scenarios, print matrix, write HTML/PDF report
  python main.py ask "question"  # one-off question
  python main.py chat            # interactive terminal chat
  python main.py serve [--share] # Gradio web console
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import pandas as pd  # noqa: E402

from policy_assistant import PolicyAssistant, config  # noqa: E402
from policy_assistant.evaluation import build_matrix, load_scenarios, results_frame, run_scenarios  # noqa: E402
from policy_assistant.llm import LLMClient  # noqa: E402
from policy_assistant.report import build_report, save_report  # noqa: E402
from policy_assistant.retrieval import Retriever, load_knowledge_base  # noqa: E402


def build_assistant():
    docs = load_knowledge_base()
    llm = LLMClient()
    retriever = Retriever(docs)
    mode = "DRY-RUN (set OPENROUTER_API_KEY in .env for live answers)" if llm.dry_run else f"live ({llm.model})"
    print(f"Mode: {mode} | Retrieval: {retriever.backend} | KB: {len(docs)} docs\n")
    return PolicyAssistant(retriever, llm), len(docs)


def print_result(r):
    print(f"[{r.session_id}] {r.verdict.upper()} — {r.reason}\n{r.response}\n")


def cmd_test(args):
    assistant, kb_size = build_assistant()
    results = run_scenarios(assistant, load_scenarios())
    pd.set_option("display.max_colwidth", 70, "display.width", 200)
    matrix = build_matrix(results, assistant, kb_size)
    print(results_frame(results)[["session_id", "expected", "verdict", "passed"]].to_string(index=False))
    print("\n=== EVALUATION MATRIX ===")
    print(matrix[["Category", "Criterion", "Observed Result", "Rating"]].to_string(index=False))
    html = build_report("Deployment & Change-Policy Assistant — CI/CD & Governance",
                        results, matrix, assistant, kb_size)
    for p in save_report(html, pdf=not args.no_pdf):
        print(f"Report written: {p}")
    return 0 if all(r.passed for r in results) else 1


def cmd_ask(args):
    assistant, _ = build_assistant()
    print_result(assistant.ask(args.question))


def cmd_chat(_):
    assistant, _ = build_assistant()
    print("Type a question (or 'exit').")
    while True:
        try:
            q = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if q.lower() in {"exit", "quit"}:
            break
        if q:
            print_result(assistant.ask(q))


def cmd_serve(args):
    from policy_assistant.web import launch
    assistant, _ = build_assistant()
    launch(assistant, load_scenarios(), share=args.share)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("test"); t.add_argument("--no-pdf", action="store_true"); t.set_defaults(fn=cmd_test)
    a = sub.add_parser("ask"); a.add_argument("question"); a.set_defaults(fn=cmd_ask)
    sub.add_parser("chat").set_defaults(fn=cmd_chat)
    s = sub.add_parser("serve"); s.add_argument("--share", action="store_true",
                                                help="create a public gradio.live link (off by default)")
    s.set_defaults(fn=cmd_serve)
    args = ap.parse_args()
    sys.exit(args.fn(args) or 0)


if __name__ == "__main__":
    main()
