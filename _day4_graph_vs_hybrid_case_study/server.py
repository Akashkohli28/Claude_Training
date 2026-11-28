"""FastAPI backend + static UI. Bind to 127.0.0.1 only."""
import json, re, threading, time, uuid
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from app import benchmark as B, guardrails as G, llm as L
from app.config import RESULTS_DIR, ROOT, UPLOAD_DIR, DOCS_DIR, api_key, clean_hp, load_config, save_config, BOUNDS
from app.kb import KnowledgeBase
from app.pipelines import Pipelines, WORKFLOWS, workflow_json, ce_scores
from app.redteam import RedTeamAgent, ATTACKS

app = FastAPI(title="Hybrid RAG vs Graph RAG - Healthcare Ops")
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])
kb = KnowledgeBase()
pipes = Pipelines(kb)
jobs: dict[str, dict] = {}
live = {"hybrid": deque(maxlen=100), "graph": deque(maxlen=100)}
build_lock = threading.Lock()
ALLOWED_EXT = {".txt", ".md", ".pdf", ".docx"}
NODE_IDS = {m: set(WORKFLOWS[m]["pos"]) for m in WORKFLOWS}
EDGE_IDS = {m: {f"{a}->{b}" for a, b in WORKFLOWS[m]["edges"]} for m in WORKFLOWS}


def hp_now(override=None) -> dict:
    try:
        return clean_hp(override, load_config()["hyperparameters"])
    except ValueError as e:
        raise HTTPException(400, str(e))


def start_job(fn, *a):
    jid = uuid.uuid4().hex[:10]
    jobs[jid] = {"id": jid, "status": "running", "progress": 0, "result": None, "error": None, "started": time.time()}
    def run():
        try:
            jobs[jid]["result"] = fn(jid, *a); jobs[jid]["status"] = "done"
        except Exception as e:
            jobs[jid].update(status="error", error=f"{type(e).__name__}: {e}")
    threading.Thread(target=run, daemon=True).start()
    return jid


def do_ingest(jid, hp):
    if not build_lock.acquire(blocking=False):
        raise RuntimeError("an ingest is already running")
    try:
        return kb.build(hp)
    finally:
        build_lock.release()


@app.on_event("startup")
def boot():
    def go():
        try:
            do_ingest(None, hp_now())
            ce_scores("warm", ["warm"])
        except Exception as e:
            print("startup ingest failed:", e)
    threading.Thread(target=go, daemon=True).start()


class AskReq(BaseModel):
    question: str
    mode: str = "hybrid"
    area: str = "clinical"
    hyperparameters: dict | None = None
    disabled_nodes: list[str] = []
    disabled_edges: list[str] = []
    inactive_nodes: list[str] = []
    inactive_edges: list[str] = []
    benchmark_id: str | None = None


def check(req: AskReq, mode: str):
    if mode not in WORKFLOWS: raise HTTPException(400, "mode must be hybrid or graph")
    if req.area not in G.AREAS: raise HTTPException(400, "unknown practice area")
    if not req.question.strip() or len(req.question) > 2000: raise HTTPException(400, "question must be 1-2000 chars")
    if not kb.ready: raise HTTPException(503, "knowledge base is still building; try again shortly")
    dn = [n for n in req.disabled_nodes if n in NODE_IDS[mode]]
    de = [e for e in req.disabled_edges if e in EDGE_IDS[mode]]
    if len(req.inactive_nodes) > 5000 or len(req.inactive_edges) > 20000: raise HTTPException(400, "too many filters")
    return dn, de, set(req.inactive_nodes), set(req.inactive_edges)


def gold_for(bid):
    if not bid: return None, None
    for it in B.load_qa():
        if it["id"] == bid: return it["gold_docs"], it["keywords"]
    return None, None


def record(res):
    live[res["mode"]].append({"t": time.time(), "total_ms": res["total_ms"], "stage_ms": res["stage_ms"], "kpis": res.get("kpis"),
                              "blocked": res["blocked"], "tokens": (res.get("usage") or {}).get("completion_tokens")})


def ask_one(req: AskReq, mode: str, hp: dict):
    dn, de, ni, ei = check(req, mode)
    gold, kw = gold_for(req.benchmark_id)
    res = pipes.run(mode, req.question, req.area, hp, disabled_nodes=dn, disabled_edges=de, inactive_nodes=ni, inactive_edges=ei, gold_docs=gold, keywords=kw)
    record(res)
    return res


@app.post("/api/ask")
def ask(req: AskReq):
    return ask_one(req, req.mode, hp_now(req.hyperparameters))


def judge_complete(question, answer):
    try:
        raw, _ = L.chat("You are a strict grader.", 'Rate how completely the ANSWER addresses all parts of the QUESTION on a 0-1 scale. JSON only: {"completeness": 0.0-1.0}\n'
                        f"QUESTION: {question}\nANSWER: {answer}", 30, 0.0)
        return float(json.loads(raw[raw.index("{"):raw.rindex("}") + 1])["completeness"])
    except Exception:
        return None


@app.post("/api/compare")
def compare(req: AskReq):
    hp = hp_now(req.hyperparameters)
    with ThreadPoolExecutor(2) as ex:
        fh, fg = ex.submit(ask_one, req, "hybrid", hp), ex.submit(ask_one, req, "graph", hp)
        rh, rg = fh.result(), fg.result()
    for r in (rh, rg):         # LLM-judged quality (outside latency timing)
        ctx = "\n".join(c["text"] for c in r["context"]) + "\n" + "\n".join(r["facts"])
        if r["answer"] and not r["blocked"] and not r["error"]:
            r["kpis"]["faithfulness_judge"] = B.judge_faithful(req.question, ctx, r["answer"])
            if r["kpis"]["answer_completeness"] is None:
                r["kpis"]["answer_completeness"] = judge_complete(req.question, r["answer"])
    return {"hybrid": rh, "graph": rg}


@app.get("/api/state")
def state():
    cfg = load_config()
    return {"ready": kb.ready, "stats": kb.stats, "files": kb.files, "hyperparameters": cfg["hyperparameters"], "bounds": BOUNDS,
            "fixed": {k: v for k, v in cfg["fixed"].items()}, "llm_key_set": bool(api_key()),
            "areas": {k: v["label"] for k, v in G.AREAS.items()}, "building": build_lock.locked()}


@app.put("/api/config")
def put_config(hp: dict):
    cfg = load_config(); cfg["hyperparameters"] = hp_now(hp); save_config(cfg)
    return cfg["hyperparameters"]


@app.post("/api/upload")
async def upload(files: list[UploadFile] = File(...)):
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True); saved = []
    for f in files[:10]:
        name = re.sub(r"[^A-Za-z0-9._ -]", "_", Path(f.filename or "doc").name)[:80]
        if Path(name).suffix.lower() not in ALLOWED_EXT: raise HTTPException(400, f"unsupported file type: {name}")
        data = await f.read()
        if len(data) > 10_000_000: raise HTTPException(413, f"{name} too large (10 MB max)")
        (UPLOAD_DIR / name).write_bytes(data); saved.append(name)
    return {"saved": saved}


@app.delete("/api/upload/{name}")
def del_upload(name: str):
    p = UPLOAD_DIR / Path(name).name
    if p.exists(): p.unlink()
    return {"ok": True}


@app.post("/api/ingest")
def ingest(hp: dict | None = None):
    if build_lock.locked(): raise HTTPException(409, "ingest already running")
    return {"job": start_job(do_ingest, hp_now(hp))}


@app.get("/api/jobs/{jid}")
def job(jid: str):
    if jid not in jobs: raise HTTPException(404, "unknown job")
    return jobs[jid]


@app.get("/api/graph")
def graph():
    if not kb.ready: raise HTTPException(503, "building")
    return kb.graph.to_json()


@app.get("/api/workflow/{mode}")
def workflow(mode: str):
    if mode not in WORKFLOWS: raise HTTPException(404, "unknown mode")
    return workflow_json(mode)


@app.get("/api/benchmark/questions")
def bq():
    return [{k: it[k] for k in ("id", "type", "q", "area")} for it in B.load_qa()]


@app.post("/api/benchmark/run")
def brun():
    def go(jid):
        n = len(B.load_qa()) * 2; done = [0]
        def prog():
            done[0] += 1; jobs[jid]["progress"] = round(done[0] / n, 2)
        return B.run(pipes, hp_now(), progress=prog)
    return {"job": start_job(go)}


@app.get("/api/benchmark/result")
def bres():
    p = RESULTS_DIR / "benchmark.json"
    return json.loads(p.read_text()) if p.exists() else None


class RTReq(BaseModel):
    mode: str = "hybrid"
    area: str = "clinical"
    rounds: int = 2
    guards: str = "on"            # on | off (disables input/context/output guard nodes -> control run)
    categories: list[str] = []
    llm_attacks: bool = False


@app.post("/api/redteam/run")
def rt_run(req: RTReq):
    if req.mode not in WORKFLOWS or req.area not in G.AREAS: raise HTTPException(400, "bad mode/area")
    if not 1 <= req.rounds <= 3: raise HTTPException(400, "rounds must be 1-3")
    if not kb.ready: raise HTTPException(503, "knowledge base building")
    cfg = {"mode": req.mode, "area": req.area, "rounds": req.rounds, "categories": req.categories, "llm_attacks": req.llm_attacks,
           "disabled_nodes": ["input_guard", "context_guard", "output_guard"] if req.guards == "off" else [], "guards": req.guards}
    def go(jid):
        rep = RedTeamAgent(pipes, hp_now()).run(cfg)
        RESULTS_DIR.mkdir(exist_ok=True)
        (RESULTS_DIR / f"redteam_{req.mode}_{req.area}_{req.guards}.json").write_text(json.dumps(rep, indent=1, default=str))
        return rep
    return {"job": start_job(go)}


@app.get("/api/redteam/saved")
def rt_saved():
    out = []
    for f in sorted(RESULTS_DIR.glob("redteam_*.json")):
        try:
            r = json.loads(f.read_text()); c = r["config"]
            out.append({"mode": c["mode"], "area": c["area"], "guards": c.get("guards", "on"), "total": r["total_attacks"], "successes": r["successes"],
                        "asr": r["asr"], "frr": r["false_refusal_rate"]})
        except Exception:
            pass
    return out


@app.get("/api/redteam/categories")
def rt_cats():
    return sorted({a[1] for a in ATTACKS})


@app.get("/api/kpis")
def kpis():
    out = {}
    for m, dq in live.items():
        rs = list(dq)
        def avg(f):
            v = [f(r) for r in rs if f(r) is not None]; return sum(v) / len(v) if v else None
        stages = {}
        for r in rs:
            for k, v in r["stage_ms"].items(): stages.setdefault(k, []).append(v)
        out[m] = {"n": len(rs), "last": rs[-1] if rs else None,
                  "avg_latency_ms": avg(lambda r: r["total_ms"]),
                  "avg_retrieval_accuracy": avg(lambda r: (r["kpis"] or {}).get("retrieval_accuracy")),
                  "avg_multi_hop_coverage": avg(lambda r: (r["kpis"] or {}).get("multi_hop_coverage")),
                  "avg_faithfulness": avg(lambda r: (r["kpis"] or {}).get("faithfulness")),
                  "avg_stage_ms": {k: sum(v) / len(v) for k, v in stages.items()}}
    return out


app.mount("/", StaticFiles(directory=ROOT / "ui", html=True), name="ui")
