"""Sparse tokenizer that preserves clinical codes/dosages and never drops negations."""
from __future__ import annotations
import re
from nltk.stem.porter import PorterStemmer

# word, or code/dosage-like token: E11.9, 500mg, 99213, 555-0142, F32.9
TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.\-][a-z0-9]+)*")
NEGATIONS = {"no", "not", "without", "never", "none", "nor", "cannot", "dont", "don't"}
STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "of", "to", "in", "on",
    "for", "and", "or", "at", "by", "with", "as", "it", "its", "this", "that", "these",
    "those", "do", "does", "my", "i", "me", "can", "will", "how", "what", "who", "about",
}
_stem = PorterStemmer()
_DIGIT = re.compile(r"\d")


def tokenize(text: str, lowercase: bool = True, stemmer: str | None = "porter",
             keep_negations: bool = True) -> list[str]:
    if lowercase:
        text = text.lower()
    text = text.replace("'", "")
    out = []
    for tok in TOKEN_RE.findall(text):
        if tok in STOPWORDS and not (keep_negations and tok in NEGATIONS):
            continue
        if tok in NEGATIONS and not keep_negations:
            continue
        # Dosages / codes (contain a digit) are never stemmed.
        if stemmer == "porter" and not _DIGIT.search(tok):
            tok = _stem.stem(tok)
        out.append(tok)
    return out


def tokenizer_from_cfg(cfg: dict):
    st = cfg["sparse_tokenizer"]
    return lambda t: tokenize(t, st["lowercase"], st["stemmer"], st["keep_negations"])
