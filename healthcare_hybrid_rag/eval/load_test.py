"""Load test against a running server. Usage: python eval/load_test.py --users 1,4,8 [--url http://127.0.0.1:8000] [--per-user 3]"""
import argparse, json, sys, time, threading
from pathlib import Path
import httpx
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from hybrid_rag.metrics import percentile

QS = [json.loads(l)["q"] for l in open(ROOT / "eval" / "qa_set.jsonl") if json.loads(l)["type"] in ("exact", "semantic")]


def one(url, q, out):
    t0 = time.perf_counter(); ttft = tte = None; toks = 0; usage = {}; err = None
    try:
        with httpx.stream("POST", url + "/api/ask", json={"question": q}, timeout=120) as r:
            for line in r.iter_lines():
                if not line.startswith("data: "): continue
                e = json.loads(line[6:]); now = time.perf_counter() - t0
                if e["type"] == "evidence" and tte is None: tte = now
                elif e["type"] == "token":
                    toks += 1
                    if ttft is None: ttft = now
                elif e["type"] == "error": err = e["message"]
                elif e["type"] == "done": usage = e.get("usage") or {}
    except Exception as ex:
        err = type(ex).__name__
    out.append({"total": time.perf_counter() - t0, "ttft": ttft, "tte": tte, "tokens": usage.get("completion_tokens") or toks, "err": err})


def run(url, n, per_user):
    res, t0 = [], time.perf_counter()
    def worker(i):
        for k in range(per_user): one(url, QS[(i * per_user + k) % len(QS)], res)
    ths = [threading.Thread(target=worker, args=(i,)) for i in range(n)]
    [t.start() for t in ths]; [t.join() for t in ths]
    wall = time.perf_counter() - t0
    f = lambda key: [r[key] for r in res if r[key] is not None]
    gen = sum(r["tokens"] for r in res)
    return {"users": n, "requests": len(res), "errors": sum(1 for r in res if r["err"]), "queries_per_sec": round(len(res) / wall, 3),
            "ttft_p50_s": percentile(f("ttft"), 50), "ttft_p95_s": percentile(f("ttft"), 95),
            "time_to_evidence_p50_s": percentile(f("tte"), 50), "time_to_evidence_p95_s": percentile(f("tte"), 95),
            "total_p50_s": percentile(f("total"), 50), "total_p95_s": percentile(f("total"), 95),
            "output_tokens_per_sec": round(gen / wall, 2), "first_error": next((r["err"] for r in res if r["err"]), None)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--users", default="1,4,8"); ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--per-user", type=int, default=3); a = ap.parse_args()
    run(a.url, 1, 1)  # warmup
    rows = [run(a.url, int(n), a.per_user) for n in a.users.split(",")]
    for r in rows: print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}))
    out = ROOT / "eval" / "results"; out.mkdir(exist_ok=True); (out / "load_test.json").write_text(json.dumps(rows, indent=1))
