import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from legalai.rag.retrievers import tokenize  # noqa: E402


class FakeEncoder:
    """Deterministic hashing bag-of-words encoder. Test double ONLY; carries no semantic/multilingual ability."""
    model_name = "fake/hash-encoder"

    def __init__(self, dim: int = 128):
        self.dim = dim

    def encode(self, texts, batch_size: int = 32):
        out = np.zeros((len(texts), self.dim))
        for i, t in enumerate(texts):
            for tok in tokenize(t):
                out[i, hash(tok) % self.dim] += 1.0
        n = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.maximum(n, 1e-9)


@pytest.fixture
def fake_encoder():
    return FakeEncoder()


FIXTURE_DIR = ROOT / "data" / "synthetic" / "corpus"


@pytest.fixture
def corpus_dir():
    return FIXTURE_DIR
