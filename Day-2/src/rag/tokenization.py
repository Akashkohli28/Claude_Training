"""Stage 3 - Tokenization & lexical prep: token budgets + dual representations.

Dual representation per chunk:
  * subword ids  (dense side)  - tiktoken or HuggingFace subword tokenizer
  * lexical tokens (sparse side) - stemmed words + exact codes (drug / lot / protocol IDs)
    + canonical clinical synonym tags
"""
from __future__ import annotations

import re
import zlib
from dataclasses import dataclass
from functools import lru_cache

from nltk.stem import PorterStemmer

from .models import Chunk
from .synonyms import synonym_tags

STOPWORDS = frozenset(
    "a an the and or but if then else of to in on at by for with from as is are was were be been being "
    "this that these those it its into than so such not no nor can could may might shall should will would "
    "do does did have has had which who whom whose what when where why how also any each per via within".split()
)
_WORD = re.compile(r"[A-Za-z0-9][A-Za-z0-9_\-./]*[A-Za-z0-9]|[A-Za-z0-9]")
_stemmer = PorterStemmer()


@lru_cache(maxsize=1)
def _default_encoder():
    try:
        import tiktoken

        return tiktoken.get_encoding("cl100k_base")
    except Exception:  # offline / no cache
        return None


def count_tokens(text: str) -> int:
    """Token count used for chunk budgeting (cl100k_base, with a safe estimate fallback)."""
    enc = _default_encoder()
    if enc is not None:
        return len(enc.encode(text, disallowed_special=()))
    return max(1, int(len(text.split()) * 1.3))


def lexical_tokens(text: str) -> list[str]:
    """Biomedical Porter stemming + stopword filtering. Codes/IDs (anything with a digit
    or an internal hyphen/slash) are kept exact so drug codes and lot numbers match exactly."""
    out: list[str] = []
    for raw in _WORD.findall(text or ""):
        tok = raw.lower().strip(".-_/")
        if not tok or tok in STOPWORDS:
            continue
        if any(c.isdigit() for c in tok) or "-" in tok or "/" in tok:
            out.append(tok)
        else:
            out.append(_stemmer.stem(tok))
    out.extend(synonym_tags(text))
    return out


@dataclass
class TokenizerInfo:
    option: str
    backend: str
    fallback: bool = False


class TokenizerStage:
    HF_MODELS = {"hf_bge": "BAAI/bge-large-en-v1.5", "hf_qwen": "Qwen/Qwen2.5-0.5B"}

    def __init__(self, option: str = "tiktoken_cl100k_base"):
        self.option = option
        self._enc = None
        self._hf = None
        self.info = self._load()

    def _load(self) -> TokenizerInfo:
        opt = self.option
        try:
            if opt.startswith("tiktoken_") or opt == "biomedical_porter":
                import tiktoken

                name = "o200k_base" if opt == "tiktoken_o200k_base" else "cl100k_base"
                self._enc = tiktoken.get_encoding(name)
                return TokenizerInfo(opt, f"tiktoken:{name}")
            if opt in self.HF_MODELS:
                from tokenizers import Tokenizer

                self._hf = Tokenizer.from_pretrained(self.HF_MODELS[opt])
                return TokenizerInfo(opt, f"hf:{self.HF_MODELS[opt]}")
        except Exception:
            pass
        return TokenizerInfo(opt, "regex-subword-fallback", fallback=True)

    def encode(self, text: str) -> list[int]:
        if self._enc is not None:
            return self._enc.encode(text, disallowed_special=())
        if self._hf is not None:
            return list(self._hf.encode(text).ids)
        return [zlib.crc32(t.lower().encode()) % 50000 for t in _WORD.findall(text)]

    def process(self, chunks: list[Chunk], budget: int) -> dict:
        """Attach token counts + dual representations; return budget accounting."""
        over = []
        total = 0
        for c in chunks:
            ids = self.encode(c.text)
            c.subword_ids = ids
            c.token_count = len(ids)
            c.lex_tokens = lexical_tokens(c.text)
            total += c.token_count
            if c.token_count > budget:
                over.append(c.chunk_id)
        return {
            "tokenizer": self.info.option,
            "backend": self.info.backend,
            "fallback": self.info.fallback,
            "chunks": len(chunks),
            "total_tokens": total,
            "max_tokens": max((c.token_count for c in chunks), default=0),
            "budget": budget,
            "over_budget_chunks": len(over),
            "over_budget_ids": over[:10],
            "avg_lexical_tokens": round(sum(len(c.lex_tokens) for c in chunks) / max(1, len(chunks)), 1),
        }
