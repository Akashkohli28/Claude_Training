"""CLI benchmark: python run_benchmark.py [--scope] [--csv out.csv]"""
import argparse
from rag.benchmark import build_default_index, by_type, run_benchmark, summarize

ap = argparse.ArgumentParser()
ap.add_argument("--scope", action="store_true", help="restrict retrieval to each question's practice area")
ap.add_argument("--csv")
a = ap.parse_args()
ix = build_default_index()
print(ix.build_stats)
df, er = run_benchmark(ix, scope=a.scope)
print("\nMean KPIs\n", summarize(df), "\n\nRCR by query type\n", by_type(df), "\n\nEntity-relation resolution:", er)
if a.csv:
    df.to_csv(a.csv, index=False)
