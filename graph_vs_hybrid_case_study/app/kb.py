"""Knowledge base: loaders -> section-aware chunks -> (vector store + BM25) and (LLM knowledge graph)."""
from __future__ import annotations
import hashlib, json, re, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from .config import CACHE_DIR, DOCS_DIR, UPLOAD_DIR, api_key, load_config
from . import llm as L

HEAD_RE = re.compile(r"^\s*((?:Section|Clause|Article|Chapter|Part)\s+[\w.\-]+)\s*[-:–—]?\s*(.*)$", re.I)
NUM_HEAD = re.compile(r"^\s*(\d+(?:\.\d+)+)\s+([A-Z].{2,80})$")
CODE_RE = re.compile(r"\b(?:[A-TV-Z]\d{2}(?:\.\d{1,4})?|\d{5}|DCR-\d{3}|PA-\d{2}|SOP-[A-Z]{2}-\d{2}|[A-Z]{2,5}-[A-Z]{2}-\d{2})\b")
TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.\-][a-z0-9]+)*")
STOP = {"a", "an", "the", "is", "are", "of", "to", "in", "on", "for", "and", "or", "at", "by", "with", "as", "it", "be", "this", "that", "what", "which", "how", "does", "do"}
_ext = re.compile(r"[^a-z0-9]+")


def tok(text: str) -> list[str]:
    return [t for t in TOKEN_RE.findall(text.lower()) if t not in STOP]


def doc_name(stem: str) -> str:
    return stem.replace("_", " ")


# ---------------- loading ----------------
def load_text(path: Path) -> str:
    s = path.suffix.lower()
    if s == ".pdf":
        from pypdf import PdfReader
        return "\n".join((p.extract_text() or "") for p in PdfReader(str(path)).pages)
    if s == ".docx":
        import docx
        return "\n".join(p.text for p in docx.Document(str(path)).paragraphs)
    return path.read_text(errors="ignore")


def split_sections(text: str) -> list[tuple[str, str, str]]:
    """-> [(section_label, title, body)]"""
    secs, label, title, buf = [], "Section 0", "Overview", []
    for line in text.splitlines():
        m = HEAD_RE.match(line) or None
        n = NUM_HEAD.match(line) if not m else None
        if m or n:
            if "".join(buf).strip():
                secs.append((label, title, "\n".join(buf).strip()))
            if m:
                label, title = m.group(1).strip(), m.group(2).strip()
            else:
                label, title = "Section " + n.group(1), n.group(2).strip()
            buf = []
        else:
            buf.append(line)
    if "".join(buf).strip():
        secs.append((label, title, "\n".join(buf).strip()))
    return secs


def chunk_file(path: Path, chunk_size: int, overlap: int) -> list[Document]:
    stem, name = path.stem, doc_name(path.stem)
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=overlap)
    out, i = [], 0
    for label, title, body in split_sections(load_text(path)):
        pieces = splitter.split_text(body) if len(body) > chunk_size else [body]
        for p in pieces:
            out.append(Document(page_content=f"{name} > {label} ({title})\n{p}",
                                metadata={"chunk_id": f"{stem}::{i}", "doc_id": stem, "doc": name, "section": label,
                                          "title": title}))
            i += 1
    return out


# ---------------- knowledge graph ----------------
EXTRACT_PROMPT = """Extract a knowledge graph from this healthcare text chunk. Return ONLY JSON:
{"entities":[{"name":"...","type":"Drug|Condition|Code|Protocol|Policy|Lab|Clause|Org|Measure"}],
 "relations":[{"source":"entity name","target":"entity name","relation":"snake_case_verb"}]}
Rules: use short canonical names (e.g. "Warfarin", "ICD-10 I48.91" -> name "I48.91", "DCR-017", "PA-12", "CPT 85610" -> "85610").
Include ICD-10/CPT/formulary-tier/prior-auth/register codes as entities. Use relations such as contraindicated_with, preferred_for, first_line_for, requires_authorization, monitored_by, billed_with, treats, governed_by, references, diagnosed_by, escalates_to, has_tier.
Only relations stated in the text. TEXT:
"""


def _key(name: str) -> str:
    return _ext.sub(" ", name.lower()).strip()


class Graph:
    def __init__(self):
        self.nodes: dict[str, dict] = {}
        self.edges: dict[str, dict] = {}
        self.adj: dict[str, list[tuple[str, str]]] = {}
        self.label_vecs: np.ndarray | None = None
        self.node_ids: list[str] = []

    def add_node(self, name: str, typ: str, chunk_id: str):
        k = _key(name)
        if not k:
            return None
        nid = "N_" + hashlib.md5(k.encode()).hexdigest()[:8]
        n = self.nodes.setdefault(nid, {"id": nid, "label": name.strip(), "type": typ or "Entity", "chunks": [], "key": k})
        if chunk_id not in n["chunks"]:
            n["chunks"].append(chunk_id)
        return nid

    def add_edge(self, s: str, t: str, rel: str, chunk_id: str, weak=False):
        if s == t or not s or not t:
            return
        eid = "E_" + hashlib.md5(f"{s}|{rel}|{t}|{chunk_id}".encode()).hexdigest()[:10]
        if eid in self.edges:
            return
        self.edges[eid] = {"id": eid, "source": s, "target": t, "relation": rel, "chunk_id": chunk_id, "weak": weak}
        self.adj.setdefault(s, []).append((eid, t))
        self.adj.setdefault(t, []).append((eid, s))

    def to_json(self) -> dict:
        deg = {n: len(self.adj.get(n, [])) for n in self.nodes}
        return {"nodes": [{"id": n["id"], "label": n["label"], "type": n["type"], "degree": deg[n["id"]],
                           "chunks": n["chunks"]} for n in self.nodes.values()],
                "edges": list(self.edges.values())}


def _fallback_extract(text: str) -> dict:
    codes = sorted(set(CODE_RE.findall(text)))
    caps = [w for w in set(re.findall(r"\b[A-Z][a-z]{4,}\b", text)) if w not in {"Section", "Standard", "Urgent", "Always"}]
    ents = [{"name": c, "type": "Code"} for c in codes] + [{"name": c, "type": "Entity"} for c in caps[:6]]
    rels = [{"source": codes[0], "target": c["name"], "relation": "co_mentioned"} for c in ents[1:4]] if codes else []
    return {"entities": ents, "relations": rels}


def _parse_json(raw: str) -> dict | None:
    try:
        return json.loads(raw[raw.index("{"):raw.rindex("}") + 1])
    except Exception:
        return None


class KnowledgeBase:
    def __init__(self):
        self.lock = threading.Lock()
        self.chunks: list[Document] = []
        self.by_id: dict[str, Document] = {}
        self.vs: InMemoryVectorStore | None = None
        self.bm25 = None
        self.graph = Graph()
        self.stats: dict = {}
        self.emb = None
        self.files: list[str] = []

    @property
    def ready(self) -> bool:
        return self.vs is not None

    def _embeddings(self):
        if self.emb is None:
            from langchain_huggingface import HuggingFaceEmbeddings
            f = load_config()["fixed"]
            instr = f["query_instruction"]

            class Emb(HuggingFaceEmbeddings):
                def embed_query(self, text):
                    return super().embed_query(instr + text)
            self.emb = Emb(model_name=f["embedding_model"], encode_kwargs={"normalize_embeddings": True})
        return self.emb

    def list_files(self) -> list[Path]:
        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        fs = [p for d in (DOCS_DIR, UPLOAD_DIR) for p in sorted(d.glob("*")) if p.suffix.lower() in (".txt", ".md", ".pdf", ".docx")]
        return fs

    def build(self, hp: dict) -> dict:
        """Builds hybrid indexes then the graph, timing each separately."""
        from langchain_community.retrievers import BM25Retriever
        files = self.list_files()
        cfg = load_config()
        # ---- hybrid index ----
        self._embeddings().embed_query("warmup")   # exclude one-off model load from timings
        t0 = time.perf_counter()
        chunks: list[Document] = []
        for p in files:
            chunks += chunk_file(p, hp["chunk_size"], cfg["fixed"]["chunk_overlap"])
        emb = self._embeddings()
        vs = InMemoryVectorStore(emb)
        vs.add_documents(chunks, ids=[c.metadata["chunk_id"] for c in chunks])
        bm25 = BM25Retriever.from_documents(chunks, preprocess_func=tok, k=50)
        hybrid_s = time.perf_counter() - t0
        # ---- graph index ----
        t1 = time.perf_counter()
        g, ex = self._build_graph(chunks)
        graph_s = time.perf_counter() - t1 + ex["cached_seconds_saved"]
        with self.lock:
            self.chunks, self.by_id = chunks, {c.metadata["chunk_id"]: c for c in chunks}
            self.vs, self.bm25, self.graph, self.files = vs, bm25, g, [p.name for p in files]
            self.stats = {"documents": len(files), "chunks": len(chunks), "nodes": len(g.nodes), "edges": len(g.edges),
                          "hybrid_index_seconds": round(hybrid_s, 2),
                          "graph_index_seconds": round(graph_s, 2),
                          "graph_measured_wall_seconds": round(time.perf_counter() - t1, 2),
                          "llm_extraction_calls": ex["calls"], "extraction_cache_hits": ex["hits"],
                          "extraction_mode": ex["mode"], "chunk_size": hp["chunk_size"],
                          "ingestion_overhead_ratio": round(graph_s / max(hybrid_s, 1e-9), 1)}
        return self.stats

    def _build_graph(self, chunks: list[Document]):
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        cache_path = CACHE_DIR / "extract.json"
        cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
        use_llm = bool(api_key())
        stats = {"calls": 0, "hits": 0, "mode": "llm" if use_llm else "rule-based-fallback", "cached_seconds_saved": 0.0}
        lock = threading.Lock()

        def work(c: Document):
            h = hashlib.md5(c.page_content.encode()).hexdigest()
            if use_llm and h in cache:
                with lock:
                    stats["hits"] += 1
                    stats["cached_seconds_saved"] += cache[h]["seconds"] / 8   # amortised over 8 workers
                return c, cache[h]["data"]
            if not use_llm:
                return c, _fallback_extract(c.page_content)
            for _ in range(2):
                t = time.perf_counter()
                try:
                    raw, _u = L.chat("You extract knowledge graphs. Output JSON only.", EXTRACT_PROMPT + c.page_content, 700, 0.0)
                except Exception:
                    continue
                data = _parse_json(raw)
                with lock:
                    stats["calls"] += 1
                if data:
                    with lock:
                        cache[h] = {"data": data, "seconds": time.perf_counter() - t}
                    return c, data
            return c, _fallback_extract(c.page_content)
        with ThreadPoolExecutor(8) as ex:
            results = list(ex.map(work, chunks))
        if use_llm:
            cache_path.write_text(json.dumps(cache))
        g = Graph()
        for c, data in results:
            cid = c.metadata["chunk_id"]
            ids = {}
            for e in data.get("entities", []):
                if isinstance(e, dict) and e.get("name"):
                    nid = g.add_node(str(e["name"]), str(e.get("type", "Entity")), cid)
                    if nid: ids[_key(str(e["name"]))] = nid
            for code in set(CODE_RE.findall(c.page_content)):          # deterministic code entities
                nid = g.add_node(code, "Code", cid)
                if nid: ids[_key(code)] = nid
            for r in data.get("relations", []):
                if not isinstance(r, dict): continue
                s = ids.get(_key(str(r.get("source", ""))))
                t = ids.get(_key(str(r.get("target", ""))))
                if not s and r.get("source"): s = g.add_node(str(r["source"]), "Entity", cid)
                if not t and r.get("target"): t = g.add_node(str(r["target"]), "Entity", cid)
                g.add_edge(s, t, str(r.get("relation", "related_to")).lower().replace(" ", "_"), cid)
            codes = [nid for k, nid in ids.items() if g.nodes[nid]["type"] == "Code"]
            others = [nid for nid in ids.values() if g.nodes[nid]["type"] != "Code"][:6]
            for cn in codes[:4]:                                        # weak same-chunk links for codes
                for on in others:
                    g.add_edge(cn, on, "co_mentioned", cid, weak=True)
        g.node_ids = list(g.nodes)
        if g.node_ids:
            g.label_vecs = np.array(self._embeddings().embed_documents([g.nodes[n]["label"] for n in g.node_ids]))
        return g, stats
