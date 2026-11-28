import numpy as np
import pytest

from src.rag.chunking import chunk_documents
from src.rag.hashing import HashingEmbedder, l2_normalize
from src.rag.indexing import SearchIndex
from src.rag.models import Chunk
from src.rag.tokenization import TokenizerStage, lexical_tokens
from src.rag.vectordb import make_store, normalize_filters


def _mk(i, area, dtype, lot="", proto=""):
    return Chunk(f"{i:032x}", f"DOC{i}", f"text number {i} about {area}",
                 {"therapeutic_area": area, "doc_type": dtype, "batch_lot": lot, "protocol_id": proto,
                  "effective_date": "2024-01-01"}, section=f"S{i}", token_count=5)


@pytest.fixture
def sample():
    chunks = [_mk(1, "oncology", "protocol", proto="PRT-101"), _mk(2, "cardiology", "protocol", proto="PRT-205"),
              _mk(3, "manufacturing", "batch_log", lot="LOT-2024-003"), _mk(4, "oncology", "sop")]
    vecs = l2_normalize(np.random.default_rng(1).normal(size=(4, 32)))
    return chunks, vecs


def test_l2_normalize_and_zero_safe():
    v = l2_normalize(np.array([[3.0, 4.0], [0.0, 0.0]]))
    assert np.allclose(v[0], [0.6, 0.8]) and np.isfinite(v).all()


def test_clinical_synonyms_match_lexically():
    assert set(lexical_tokens("shortness of breath")) & set(lexical_tokens("dyspnea"))
    assert "lot-2024-003" in lexical_tokens("batch LOT-2024-003")  # exact code preserved


def test_hashing_embedder_synonym_similarity():
    e = HashingEmbedder().embed(["patient with dyspnea", "patient with shortness of breath", "chocolate cake recipe"])
    assert e[0] @ e[1] > e[0] @ e[2]


@pytest.mark.parametrize("opt", ["tiktoken_cl100k_base", "tiktoken_o200k_base", "hf_bge", "biomedical_porter"])
def test_tokenizer_dual_representation_and_budget(docs, opt):
    chunks, _ = chunk_documents(docs, "recursive", 512, 64)
    info = TokenizerStage(opt).process(chunks, budget=512)
    assert all(c.subword_ids and c.lex_tokens and c.token_count == len(c.subword_ids) for c in chunks)
    assert info["over_budget_chunks"] == 0


@pytest.mark.parametrize("kind,bm25", [("flat", False), ("hnsw", False), ("hybrid_rrf", True)])
def test_index_search_and_stats(sample, kind, bm25):
    chunks, vecs = sample
    idx = SearchIndex(kind, ef_search=32)
    stats = idx.build(vecs, [c.lex_tokens or lexical_tokens(c.text) for c in chunks])
    assert stats["build_ms"] >= 0 and stats["memory_bytes"] > 0
    hits = idx.search(vecs[2], lexical_tokens("number 3 manufacturing"), 2)
    assert hits[0]["idx"] == 2
    if kind != "flat":
        idx.set_ef_search(8)
        assert idx.stats["params"]["efSearch"] == 8


def test_rrf_uses_both_rankings(sample):
    chunks, vecs = sample
    idx = SearchIndex("hybrid_rrf")
    idx.build(vecs, [lexical_tokens(c.text) for c in chunks])
    hits = idx.search(vecs[0], lexical_tokens("manufacturing"), 4)
    assert any(h["bm25_rank"] for h in hits) and any(h["dense_rank"] for h in hits)


@pytest.mark.parametrize("backend", ["faiss", "chroma", "qdrant"])
def test_vector_store_filter_reload_and_atomic_rebuild(tmp_path, sample, backend):
    chunks, vecs = sample
    store = make_store(backend, tmp_path)
    info = store.rebuild(chunks, vecs)
    assert info["count"] == 4 and store.count() == 4
    assert store.filter_ids({"therapeutic_area": "Oncology"}) == {chunks[0].chunk_id, chunks[3].chunk_id}
    assert store.filter_ids({"batch_lot": "lot-2024-003"}) == {chunks[2].chunk_id}
    assert store.filter_ids({"therapeutic_area": "oncology", "doc_type": "sop"}) == {chunks[3].chunk_id}
    assert store.filter_ids(None) is None
    pl = store.get_payloads([chunks[1].chunk_id])[chunks[1].chunk_id]
    assert pl["protocol_id"] == "PRT-205" and "text" in pl
    loaded, lv = store.load_all()
    assert [c.chunk_id for c in loaded] == [c.chunk_id for c in chunks]
    assert np.allclose(lv, vecs, atol=1e-5)

    # invalid input is rejected and the previous collection stays untouched
    with pytest.raises(ValueError):
        store.rebuild(chunks, vecs[:2])
    with pytest.raises(ValueError):
        store.rebuild(chunks + [chunks[0]], np.vstack([vecs, vecs[:1]]))
    assert store.count() == 4 and len(store.load_all()[0]) == 4
    store.rebuild(chunks[:2], vecs[:2])
    assert store.count() == 2


def test_filter_normalization_ignores_unknown_keys():
    assert normalize_filters({"protocol_id": "prt-205", "evil": "x; DROP", "doc_type": ""}) == {"protocol_id": ["PRT-205"]}


def test_faiss_store_mid_build_failure_keeps_old_collection(tmp_path, sample, monkeypatch):
    import src.rag.vectordb as vdb

    chunks, vecs = sample
    store = make_store("faiss", tmp_path)
    store.rebuild(chunks, vecs)
    monkeypatch.setattr(vdb.faiss, "write_index", lambda *a, **k: (_ for _ in ()).throw(OSError("disk full")))
    with pytest.raises(OSError):
        store.rebuild(chunks[:1], vecs[:1])
    assert store.count() == 4 and not (tmp_path / "faiss.tmp").exists()


def test_chroma_mid_build_failure_keeps_old_collection(tmp_path, sample, monkeypatch):
    chunks, vecs = sample
    store = make_store("chroma", tmp_path)
    store.rebuild(chunks, vecs)
    real = store.client.create_collection

    def boom(name, *a, **k):
        col = real(name, *a, **k)
        monkeypatch.setattr(type(col), "add", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("insert failed")))
        return col

    monkeypatch.setattr(store.client, "create_collection", boom)
    with pytest.raises(RuntimeError):
        store.rebuild(chunks[:1], vecs[:1])
    monkeypatch.undo()
    assert store.count() == 4
