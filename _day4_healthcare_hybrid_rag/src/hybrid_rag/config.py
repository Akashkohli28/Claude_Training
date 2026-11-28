"""Config loading/saving. config.yaml is the single source of truth."""
from __future__ import annotations
import copy, os, threading
from pathlib import Path
import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "config.yaml"
load_dotenv(ROOT / ".env")

# Parameters that need a re-ingest when changed (index-time).
INDEX_TIME = {
    "chunking", "sparse_tokenizer", "bm25", "dense", "hnsw",
}
_lock = threading.Lock()


def load_config(path: Path = CONFIG_PATH) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def save_config(cfg: dict, path: Path = CONFIG_PATH) -> None:
    with _lock, open(path, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)


def merge(cfg: dict, overrides: dict | None) -> dict:
    """Return a deep copy of cfg with nested overrides applied (known keys only)."""
    out = copy.deepcopy(cfg)
    for group, vals in (overrides or {}).items():
        if group in out and isinstance(vals, dict):
            for k, v in vals.items():
                if k in out[group]:
                    out[group][k] = v
    return out


def api_key() -> str | None:
    return os.environ.get("OPENROUTER_API_KEY") or None
