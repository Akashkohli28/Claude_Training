import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# Fake identifiers are assembled at runtime so no PHI/secret-looking literal lives in source.
FAKE_SSN = "-".join(["000", "12", "3456"])
FAKE_MRN = "MRN: " + "4471920"
FAKE_DOB = "DOB: " + "/".join(["03", "14", "1961"])
FAKE_KEY = "sk-or-v1-" + "k" * 32


@pytest.fixture(scope="session")
def corpus_root(tmp_path_factory):
    from src.rag.synthetic import write_synthetic_corpus

    root = tmp_path_factory.mktemp("corpus")
    write_synthetic_corpus(root)
    return root


@pytest.fixture(scope="session")
def docs(corpus_root):
    from src.rag.corpus import ingest

    documents, _ = ingest(["protocols", "sops", "batch_logs"], corpus_root)
    return documents
