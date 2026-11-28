from __future__ import annotations
import os, threading
from pathlib import Path
import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT.parent / ".env")   # reuse the parent project's .env (OPENROUTER_API_KEY)
load_dotenv(ROOT / ".env")
CONFIG_PATH = ROOT / "config.yaml"
DOCS_DIR = ROOT / "data" / "docs"
UPLOAD_DIR = ROOT / "data" / "uploads"
CACHE_DIR = ROOT / "data" / "cache"
RESULTS_DIR = ROOT / "results"
_lock = threading.Lock()

BOUNDS = {"chunk_size": (200, 1500), "top_k": (1, 20), "rerank_top_n": (1, 10), "graph_hops": (1, 3)}


def load_config() -> dict:
    return yaml.safe_load(CONFIG_PATH.read_text())


def save_config(cfg: dict) -> None:
    with _lock:
        CONFIG_PATH.write_text(yaml.safe_dump(cfg, sort_keys=False))


def api_key() -> str | None:
    return os.environ.get("OPENROUTER_API_KEY") or None


def clean_hp(hp: dict | None, base: dict) -> dict:
    """Validate hyperparameter overrides against BOUNDS; unknown keys are dropped."""
    out = dict(base)
    for k, v in (hp or {}).items():
        if k in BOUNDS:
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise ValueError(f"{k} must be a number")
            lo, hi = BOUNDS[k]
            if not lo <= v <= hi:
                raise ValueError(f"{k} must be in [{lo}, {hi}]")
            out[k] = int(v)
    return out
