---
name: healthcare-rag-architect
description: Use when building or modifying any of the 6 RAG pipeline stages (ingestion, chunking, tokenization, embedding, indexing, vector DB). Enforces chunk overlap invariants, table/protocol integrity, L2 vector normalization, and deterministic abstention below the similarity threshold.
---

# Healthcare RAG Architect

Apply these invariants to every change in `src/rag/`. Treat violations as bugs.

## 1. Chunk overlap invariant (10%-15%)
- For overlapping chunkers, overlap must be between 10% and 15% of chunk size.
- Fixed-size default: 512 tokens with 64-token overlap (12.5%, valid).
- Add an assertion or test that rejects overlap outside 10%-15%.

## 2. Table and protocol integrity
- Never split a dosage table, an inclusion/exclusion criteria list, or a batch release
  tolerance table across chunk boundaries.
- If an atomic block exceeds the token budget, keep it whole in its own chunk and flag it
  (e.g. `oversize=True`) rather than cutting it.
- Header/section splitting must keep a section heading attached to its content.

## 3. Deterministic chunk IDs
- `chunk_hash` = SHA-256 of the normalized chunk text (plus stable source ID). Same input
  must always yield the same ID. No timestamps, UUIDs or randomness.
- Cache embeddings by `chunk_hash` so identical text is never embedded twice.

## 4. L2 normalization
- L2-normalize every dense vector (query and document) before indexing or searching, so
  inner product equals exact cosine similarity.
- Guard against zero vectors (do not divide by zero).
- Test: `abs(np.linalg.norm(v) - 1.0) < 1e-5` for stored vectors.

## 5. Deterministic abstention (< 0.40)
- If the top retrieval similarity is below 0.40, do NOT generate an answer. Return an
  explicit abstention ("insufficient evidence in the indexed documents").
- The threshold lives in one named constant, configurable in the UI but defaulting to 0.40.
- Never pad a weak retrieval with model background knowledge.

## 6. Redaction before chunking
- PHI/PII redaction happens in Stage 1, before chunking, so identifiers never reach
  chunks, embeddings, caches or indexes.

## 7. Metadata
- Preserve `protocol_id`, `therapeutic_area`, `batch_lot`, `effective_date`, document type
  on every chunk so Stage 6 can filter by them.

## Checklist before finishing a RAG change
- [ ] Overlap within 10%-15%
- [ ] No table/criteria split
- [ ] chunk_hash deterministic
- [ ] Vectors L2-normalized
- [ ] Abstention below 0.40 enforced and tested
- [ ] Redaction runs before chunking
