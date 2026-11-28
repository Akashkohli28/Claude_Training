import pytest

from tests.conftest import FAKE_DOB, FAKE_MRN, FAKE_SSN
from src.rag.chunking import chunk_documents, chunk_id_for
from src.rag.config import PipelineConfig, validate_overlap
from src.rag.redaction import contains_phi, redact


def test_redaction_removes_phi_and_reports_counts_only():
    text = f"Patient: Jane Roe, {FAKE_DOB}, {FAKE_MRN}, SSN {FAKE_SSN}, call 555-010-4477."
    r = redact(text)
    assert not contains_phi(r.text)
    assert FAKE_SSN not in r.text and "4471920" not in r.text
    assert {"SSN", "MRN", "DOB", "PHONE", "NAME"} <= set(r.counts)


def test_ingest_redacts_before_chunking_and_extracts_metadata(docs):
    assert len(docs) == 16
    assert not any(contains_phi(d.text) for d in docs)
    prt = next(d for d in docs if d.doc_id == "PRT-205")
    assert prt.metadata["protocol_id"] == "PRT-205"
    assert prt.metadata["therapeutic_area"] == "cardiology"
    assert prt.metadata["effective_date"] == "2024-07-01"
    dev = next(d for d in docs if d.doc_id == "DEV-2024-003")
    assert dev.metadata["batch_lot"] == "LOT-2024-003"


def test_watermarks_and_page_headers_removed(docs):
    for d in docs:
        assert "CONFIDENTIAL - INTERNAL" not in d.text
        assert "Page 1 of 9" not in d.text


@pytest.mark.parametrize("strategy", ["fixed", "recursive", "semantic"])
def test_atomic_blocks_never_split(docs, strategy):
    for size, overlap in [(512, 64), (128, 16)]:
        chunks, trace = chunk_documents(docs, strategy, size, overlap)
        assert trace["atomic_blocks_total"] > 0
        assert trace["atomic_blocks_intact"] == trace["atomic_blocks_total"]
        assert all(c.token_count <= size or c.oversize for c in chunks)


def test_chunk_ids_are_deterministic(docs):
    a, _ = chunk_documents(docs, "recursive", 512, 64)
    b, _ = chunk_documents(docs, "recursive", 512, 64)
    assert [c.chunk_id for c in a] == [c.chunk_id for c in b]
    assert chunk_id_for("X", "a  b") == chunk_id_for("X", "a b")


def test_overlap_invariant():
    validate_overlap(512, 64)
    for bad in (0, 10, 100, 128):
        with pytest.raises(ValueError):
            validate_overlap(512, bad)
    with pytest.raises(ValueError):
        PipelineConfig(chunking="fixed", chunk_tokens=512, chunk_overlap=200)


def test_fixed_chunks_overlap_when_text_is_long():
    from src.rag.models import Document

    words = " ".join(f"word{i} sentence" for i in range(400)) + "."
    doc = Document("LONG", "sop", "x", "# Title\n\n" + words, {})
    chunks, trace = chunk_documents([doc], "fixed", 128, 16)
    assert len(chunks) > 2
    first_tail = chunks[0].text.split()[-5:]
    assert " ".join(first_tail[-3:]) in chunks[1].text  # overlap carried into next chunk
