"""Central configuration, invariants and the pydantic v2 pipeline config."""
from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
CORPUS_DIR = DATA_DIR / "corpus"
STORE_DIR = DATA_DIR / "store"
CACHE_DIR = DATA_DIR / "cache"
LOGS_DIR = PROJECT_ROOT / "logs"

# --- Invariants from the healthcare-rag-architect / clinical-harness-auditor skills ---
ABSTAIN_THRESHOLD = 0.40          # abstain when best cosine similarity is below this
CHUNK_TOKENS = 512
CHUNK_OVERLAP = 64                # 12.5% of 512
OVERLAP_MIN_RATIO = 0.10
OVERLAP_MAX_RATIO = 0.15
MAX_ITERATIONS = 5                # ReAct loop bound
CIRCUIT_BREAKER_LIMIT = 2         # identical tool failures before the breaker trips
TRIAGE_TEMPERATURE = 0.0
SYNTHESIS_TEMPERATURE = 0.0

# --- Index parameters ---
HNSW_M = 16
HNSW_EF_CONSTRUCTION = 200
HNSW_EF_SEARCH_DEFAULT = 64
RRF_K = 60

# --- OpenRouter resilience ---
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
OPENROUTER_TIMEOUT_S = 30
OPENROUTER_MAX_RETRIES = 4        # retry cap for HTTP 429 (waits 1s, 2s, 4s, 8s)

DISCLAIMER = (
    "Informational summary of internal documents only. This is not medical advice, a diagnosis, "
    "a treatment recommendation or a regulatory determination. Verify against the controlled "
    "source document and consult qualified clinical, quality or regulatory professionals."
)

FILTER_KEYS = ("therapeutic_area", "doc_type", "batch_lot", "protocol_id")

CHUNKING_OPTIONS = {
    "fixed": "Fixed-Size (512 tokens, 64-token overlap)",
    "recursive": "Recursive Section / Clinical Header Split",
    "semantic": "Semantic Similarity Breakpoint Splitting",
}
TOKENIZER_OPTIONS = {
    "tiktoken_cl100k_base": "tiktoken (cl100k_base)",
    "tiktoken_o200k_base": "tiktoken (o200k_base)",
    "hf_bge": "HuggingFace Subword (BGE)",
    "hf_qwen": "HuggingFace Subword (Qwen)",
    "biomedical_porter": "Biomedical Porter Stemmer + Stopword Filtering",
}
EMBEDDING_OPTIONS = {
    "openrouter": "OpenRouter API (text-embedding-3-small)",
    "local_bge": "Local Dense Bi-Encoder (BAAI/bge-large-en-v1.5)",
    "hybrid": "Hybrid Sparse + Dense (BM25 + BGE)",
}
INDEX_OPTIONS = {
    "flat": "Flat Exact Search (IndexFlatIP)",
    "hnsw": "HNSW Graph (M=16, efConstruction=200)",
    "hybrid_rrf": "Hybrid RRF (BM25 + HNSW, k=60)",
}
VECTORDB_OPTIONS = {
    "faiss": "FAISS (serialized index + SQLite metadata)",
    "chroma": "ChromaDB (persistent collection)",
    "qdrant": "Qdrant (local disk, payload filters)",
}
CORPUS_OPTIONS = {
    "protocols": "Clinical Trial Protocols & Investigator Brochures (DOCX/PDF/MD)",
    "sops": "Pharmacovigilance & Quality SOP Vault (Markdown)",
    "batch_logs": "Structured Batch Deviation & Safety Logs (JSON/CSV)",
}


def validate_overlap(size: int, overlap: int) -> None:
    """Enforce the 10%-15% chunk overlap invariant."""
    if size <= 0:
        raise ValueError("chunk size must be positive")
    ratio = overlap / size
    if not (OVERLAP_MIN_RATIO - 1e-9 <= ratio <= OVERLAP_MAX_RATIO + 1e-9):
        raise ValueError(
            f"chunk overlap {overlap}/{size} = {ratio:.1%} violates the "
            f"{OVERLAP_MIN_RATIO:.0%}-{OVERLAP_MAX_RATIO:.0%} invariant"
        )


class PipelineConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    corpora: list[Literal["protocols", "sops", "batch_logs"]] = Field(
        default_factory=lambda: ["protocols", "sops", "batch_logs"]
    )
    chunking: Literal["fixed", "recursive", "semantic"] = "recursive"
    chunk_tokens: int = Field(CHUNK_TOKENS, ge=64, le=4096)
    chunk_overlap: int = Field(CHUNK_OVERLAP, ge=0)
    tokenizer: Literal[
        "tiktoken_cl100k_base", "tiktoken_o200k_base", "hf_bge", "hf_qwen", "biomedical_porter"
    ] = "tiktoken_cl100k_base"
    embedding: Literal["openrouter", "local_bge", "hybrid"] = "local_bge"
    index: Literal["flat", "hnsw", "hybrid_rrf"] = "hnsw"
    vectordb: Literal["faiss", "chroma", "qdrant"] = "faiss"
    ef_search: int = Field(HNSW_EF_SEARCH_DEFAULT, ge=1, le=2048)
    top_k: int = Field(5, ge=1, le=50)
    abstain_threshold: float = Field(ABSTAIN_THRESHOLD, ge=0.0, le=1.0)
    require_lexical_support: bool = True   # secondary guard: best hits must share >=1 query term

    @model_validator(mode="after")
    def _check_overlap(self) -> "PipelineConfig":
        if self.chunking in ("fixed", "recursive"):
            validate_overlap(self.chunk_tokens, self.chunk_overlap)
        return self
