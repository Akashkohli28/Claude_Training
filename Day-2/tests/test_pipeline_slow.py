"""End-to-end tests with the real local BGE model (excluded from the hook run: -m 'not slow')."""
import pytest

from src.rag.config import PipelineConfig
from src.rag.pipeline import RAGPipeline

pytestmark = pytest.mark.slow

COMBOS = [
    dict(chunking="recursive", tokenizer="tiktoken_cl100k_base", embedding="local_bge", index="hnsw", vectordb="faiss"),
    dict(chunking="fixed", tokenizer="biomedical_porter", embedding="hybrid", index="hybrid_rrf", vectordb="chroma"),
    dict(chunking="semantic", tokenizer="hf_bge", embedding="local_bge", index="flat", vectordb="qdrant"),
]


@pytest.mark.parametrize("combo", COMBOS, ids=lambda c: f"{c['chunking']}-{c['index']}-{c['vectordb']}")
def test_switching_options_end_to_end(tmp_path, corpus_root, combo):
    p = RAGPipeline(PipelineConfig(**combo), corpus_root=corpus_root, store_root=tmp_path / "s", cache_dir=tmp_path / "c")
    trace = p.build()
    assert trace["stage4"]["norm_min"] > 0.999 and trace["stage4"]["norm_max"] < 1.001

    r = p.retrieve("What are the exclusion criteria?", {"protocol_id": "PRT-205"})
    assert not r.abstained and all(h.payload["protocol_id"] == "PRT-205" for h in r.hits)

    r = p.retrieve("shortness of breath reporting within 24 hours")           # synonym of dyspnea
    assert not r.abstained and r.hits[0].score >= 0.40

    r = p.retrieve("What is the endotoxin release limit?")
    assert not r.abstained and "0.5 EU/mL" in r.hits[0].payload["text"]

    r = p.retrieve("deviation details", {"batch_lot": "LOT-2024-003"})
    assert r.hits and all(h.payload["batch_lot"] == "LOT-2024-003" for h in r.hits)

    assert p.retrieve("best chocolate cake recipe with frosting").abstained
    assert p.retrieve("anything", {"protocol_id": "PRT-999"}).reason == "no_documents_match_filters"

    p2 = RAGPipeline(PipelineConfig(**combo), store_root=tmp_path / "s", cache_dir=tmp_path / "c")
    p2.load_persisted()                                                      # persistence round trip
    assert len(p2.chunks) == len(p.chunks)
    assert not p2.retrieve("exclusion criteria", {"protocol_id": "PRT-101"}).abstained


def test_embedding_cache_prevents_duplicate_work(tmp_path, corpus_root):
    cfg = PipelineConfig(embedding="local_bge")
    RAGPipeline(cfg, corpus_root=corpus_root, store_root=tmp_path / "s", cache_dir=tmp_path / "c").build()
    t = RAGPipeline(cfg, corpus_root=corpus_root, store_root=tmp_path / "s", cache_dir=tmp_path / "c").build()
    assert t["stage4"]["cache_misses"] == 0 and t["stage4"]["cache_hits"] == t["stage2"]["chunks"]
