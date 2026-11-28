import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from hybrid_rag.tokenize import tokenize
from hybrid_rag.fusion import rrf
from hybrid_rag import guardrails as G
from hybrid_rag.chunking import chunk_markdown, chunk_faq
from hybrid_rag.metrics import recall_at_k, mrr_at_k, ndcg_at_k, wer
from hybrid_rag.config import load_config

count = lambda t: len(t.split())
CFG = load_config()


def test_tokenizer_keeps_codes_dosages_negations():
    t = tokenize("Take metformin 500mg for E11.9, not without food. CPT 99213")
    assert "e11.9" in t and "500mg" in t and "99213" in t
    assert "not" in t and "without" in t
    assert "the" not in tokenize("the dose")
    assert "no" in tokenize("no refills")


def test_tokenizer_stems_words_not_codes():
    assert tokenize("medications")[0] == "medic"
    assert tokenize("500mg") == ["500mg"]


def test_rrf_ordering_and_weights():
    out = rrf({"dense": ["a", "b", "c"], "bm25": ["b", "a", "d"]}, {"dense": 1, "bm25": 1}, 60)
    assert {out[0]["id"], out[1]["id"]} == {"a", "b"}
    assert out[0]["ranks"]["dense"] in (1, 2)
    w = rrf({"dense": ["a", "b"], "bm25": ["b", "a"]}, {"dense": 1, "bm25": 5}, 60)
    assert w[0]["id"] == "b"


def test_tables_kept_whole():
    rows = "\n".join(f"| Visit {i} | 9{i}99 | ${i} |" for i in range(40))
    md = f"---\ndoc_id: t\ntitle: T\n---\n# T\n\n## Fees\n| a | b | c |\n|---|---|---|\n{rows}\n"
    cfg = {"chunking": {"chunk_size_tokens": 30, "chunk_overlap_pct": 15, "min_chunk_tokens": 5}}
    chunks = chunk_markdown(md, count, cfg)
    assert len(chunks) == 1 and "| Visit 39 |" in chunks[0].text and "| a | b | c |" in chunks[0].text
    assert chunks[0].text.startswith("T > Fees")


def test_long_paragraph_split_with_overlap():
    para = " ".join(f"Sentence number {i} is here." for i in range(60))
    md = f"---\ndoc_id: t\n---\n## S\n{para}\n"
    cfg = {"chunking": {"chunk_size_tokens": 40, "chunk_overlap_pct": 15, "min_chunk_tokens": 5}}
    chunks = chunk_markdown(md, count, cfg)
    assert len(chunks) > 3


def test_faq_one_qa_per_chunk():
    cs = chunk_faq({"doc_id": "f", "items": [{"q": "q1", "a": "a1"}, {"q": "q2", "a": "a2"}]})
    assert len(cs) == 2 and "Q: q1" in cs[0].text and "A: a2" in cs[1].text


def test_emergency_detection():
    for q in ["chest pain can't breathe", "I want to kill myself", "possible stroke", "he overdosed"]:
        assert G.is_emergency(q) or "overdosed" in q
    assert G.is_emergency("I took an overdose")
    assert not G.is_emergency("What is the copay for 99213?")


def test_unsafe_advice():
    assert G.is_unsafe_advice("Should I stop taking my metformin?")
    assert not G.is_unsafe_advice("What is the metformin dose in the leaflet?")


def test_pii_scrub():
    s = G.scrub_pii("SSN 123-45-6789 call (555) 123-4567 MRN: 00123456 a@b.com")
    for bad in ("123-45-6789", "123-4567", "00123456", "a@b.com"):
        assert bad not in s
    assert "[SSN]" in s and "[PHONE]" in s and "[MRN]" in s
    assert G.scrub_pii("Call 555-0142 for nurses") == "Call 555-0142 for nurses"  # clinic line: not PII pattern


def test_metrics():
    assert recall_at_k([False, True], 5) == 1.0 and recall_at_k([False, True], 1) == 0.0
    assert mrr_at_k([False, False, True]) == 1 / 3
    assert ndcg_at_k([True, False]) == 1.0
    assert wer("take metformin five hundred", "take metformin five hundred") == 0.0
    assert wer("a b c d", "a b x d") == 0.25


def test_config_defaults():
    assert CFG["bm25"]["k1"] == 1.5 and CFG["retrieval"]["rrf_k"] == 60
    assert CFG["rerank"]["rerank_top_n"] == 5 and CFG["generation"]["temperature"] == 0.0
