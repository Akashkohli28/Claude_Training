"""FastAPI server (bind to 127.0.0.1 only). Serves ui/ and the JSON/SSE API."""
import json, os, sys, tempfile, threading
from pathlib import Path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from hybrid_rag import store
from hybrid_rag.config import INDEX_TIME, api_key, load_config, save_config, merge
from hybrid_rag.pipeline import RagPipeline

app = FastAPI(title="Healthcare Hybrid RAG")
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])  # anti DNS-rebinding
pipe = RagPipeline()
ingest_lock = threading.Lock()
last_ingest: dict = {}
@app.on_event("startup")
def warmup():
    def go():
        try:
            pipe.retrieve("warmup")
        except Exception:
            pass  # index may not exist yet
    threading.Thread(target=go, daemon=True).start()


QUERY_TIME = {"retrieval", "rerank", "generation"}
BOUNDS = {"top_k_dense": (1, 100), "top_k_bm25": (1, 100), "rrf_k": (1, 200),
          "weight_dense": (0, 5), "weight_bm25": (0, 5), "rerank_top_n": (1, 10),
          "min_rerank_score": (0, 1), "rerank_pool": (1, 30), "min_dense_similarity": (0, 1), "temperature": (0, 2), "max_tokens": (50, 2000)}
LOCKED = {"base_url"}  # never accept a client-supplied outbound endpoint


def sanitize(overrides: dict | None) -> dict:
    clean = {}
    for g, vals in (overrides or {}).items():
        if g not in QUERY_TIME or not isinstance(vals, dict):
            continue
        for k, v in vals.items():
            if k in LOCKED or k not in pipe.cfg[g]:
                continue
            if k in BOUNDS:
                if isinstance(v, bool) or not isinstance(v, (int, float)):
                    raise HTTPException(400, f"{k} must be a number")
                lo, hi = BOUNDS[k]
                if not lo <= v <= hi:
                    raise HTTPException(400, f"{k} must be in [{lo}, {hi}]")
            elif k == "llm_model" and not isinstance(v, str):
                raise HTTPException(400, "llm_model must be a string")
            elif k == "reranker_model":
                continue  # index/model swaps are not live-tunable
            clean.setdefault(g, {})[k] = v
    return clean


class Ask(BaseModel):
    question: str
    overrides: dict | None = None
    where: dict | None = None


class Feedback(BaseModel):
    up: bool


@app.post("/api/ask")
def ask(body: Ask):
    if not body.question.strip() or len(body.question) > 2000:
        raise HTTPException(400, "question must be 1-2000 characters")
    ov = sanitize(body.overrides)
    def gen():
        try:
            for ev in pipe.ask_stream(body.question, ov, body.where):
                yield f"data: {json.dumps(ev)}\n\n"
        except FileNotFoundError:
            yield f"data: {json.dumps({'type': 'error', 'message': 'Index not built. Click Re-ingest.'})}\n\n"
        except Exception as e:
            yield f"data: {json.dumps({'type': 'error', 'message': 'Internal error: ' + type(e).__name__})}\n\n"
    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.post("/api/transcribe")
async def transcribe(file: UploadFile = File(...)):
    from hybrid_rag.asr import transcribe as run
    data = await file.read()
    if len(data) > 25_000_000:
        raise HTTPException(413, "audio too large")
    with tempfile.NamedTemporaryFile(suffix=".webm", delete=False) as f:
        f.write(data); p = f.name
    try:
        import anyio
        text = await anyio.to_thread.run_sync(run, p, pipe.cfg)
    except Exception as e:
        raise HTTPException(500, f"ASR failed: {type(e).__name__}")
    finally:
        os.unlink(p)
    return {"text": text}


@app.get("/api/config")
def get_config():
    return {"config": pipe.cfg, "index_time_groups": sorted(INDEX_TIME), "query_time_groups": sorted(QUERY_TIME),
            "bounds": BOUNDS}


@app.put("/api/config")
def put_config(overrides: dict):
    clean = sanitize(overrides)
    if not clean:
        raise HTTPException(400, "No editable query-time parameters supplied (index-time params need re-ingest via config.yaml)")
    pipe.cfg = merge(pipe.cfg, clean)
    save_config(pipe.cfg)
    return {"config": pipe.cfg}


@app.post("/api/ingest")
def ingest_ep():
    from hybrid_rag.ingest import ingest
    global last_ingest
    if not ingest_lock.acquire(blocking=False):
        raise HTTPException(409, "ingest already running")
    try:
        pipe.cfg = load_config()  # pick up index-time edits made in config.yaml
        last_ingest = ingest(ROOT / "data" / "raw", pipe.cfg)
        pipe.reload()
        return last_ingest
    finally:
        ingest_lock.release()


@app.get("/api/kpis")
def kpis():
    def j(name):
        p = ROOT / "eval" / "results" / name
        return json.loads(p.read_text()) if p.exists() else None
    return {"offline": j("kpis.json"), "load_test": j("load_test.json"), "asr": j("wer.json"),
            "live": pipe.stats.summary(), "ingest": last_ingest or None}


@app.post("/api/feedback")
def feedback(f: Feedback):
    pipe.stats.add_feedback(f.up)
    return {"ok": True}


@app.get("/api/health")
def health():
    try:
        n = store.get_collection().count()
    except Exception:
        n = None
    return {"ok": True, "indexed_chunks": n, "openrouter_key_set": bool(api_key()),
            "llm_model": pipe.cfg["generation"]["llm_model"]}


app.mount("/", StaticFiles(directory=ROOT / "ui", html=True), name="ui")
