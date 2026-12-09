"""Central configuration. Secrets come from the environment / .env only."""
import os
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:  # python-dotenv is optional
    pass

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
REPORTS_DIR = ROOT / "reports"

OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY", "").strip()
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
OPENROUTER_MODEL = os.environ.get("OPENROUTER_MODEL", "anthropic/claude-haiku-4.5")

RETRIEVER_BACKEND = os.environ.get("RETRIEVER_BACKEND", "embeddings").lower()
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
# Score scales differ by backend: cosine over embeddings vs. sparse TF-IDF.
# TF-IDF is a coarse fallback and separates in/out-of-scope poorly; prefer embeddings.
DEFAULT_THRESHOLDS = {"embeddings": 0.32, "tfidf": 0.17}
_override = os.environ.get("MIN_RELEVANCE_SCORE", "").strip()
MIN_RELEVANCE_SCORE = float(_override) if _override else None  # None -> per-backend default
TOP_K = 3
