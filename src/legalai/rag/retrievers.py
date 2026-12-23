"""BM25, dense (in-memory or Qdrant), hybrid (RRF / weighted) retrieval and optional reranking."""
from __future__ import annotations

import math
import re
import uuid
from typing import Protocol, Sequence

import numpy as np
from rank_bm25 import BM25Okapi

from ..exceptions import RetrievalError
from ..logging_utils import get_logger
from ..nlp.normalize import normalize_for_model
from ..schemas import Chunk, RetrievedChunk

log = get_logger(__name__)

_STOP = {
    # fr
    "le", "la", "les", "des", "du", "de", "un", "une", "est", "sont", "pour", "dans", "avec", "que", "qui",
    "quel", "quelle", "quels", "quelles", "comment", "peut", "et", "ou", "sur", "par", "au", "aux", "ce",
    "cette", "en", "a", "il", "elle", "d", "l", "qu", "ne", "pas", "se", "son", "sa", "ses", "cas",
    # en
    "the", "is", "are", "what", "how", "can", "of", "and", "for", "with", "do", "does", "to", "in", "on",
    "a", "an", "it", "be", "if", "which", "who", "when", "where", "i", "my", "that", "this", "or",
    # ar (normalized: ة->ه, ى->ي, أ/إ->ا)
    "ما", "هي", "هو", "من", "في", "على", "الي", "عن", "هل", "كيف", "ان", "او", "ذلك", "هذا", "هذه",
    "التي", "الذي", "كم", "اين", "متي", "لا", "قد",
    # darja / arabizi
    "واش", "شنو", "شكون", "كيفاش", "wach", "chno", "chkoun", "kifach", "ta3", "el", "fi", "li", "w",
}
_TOK = re.compile(r"[A-Za-z0-9\u0600-\u06FF]+")


def tokenize(text: str) -> list[str]:
    toks = _TOK.findall(normalize_for_model(text))
    out = []
    for t in toks:
        if t.startswith("ال") and len(t) > 4:      # crude Arabic definite-article strip
            t = t[2:]
        elif t.isascii() and len(t) > 3 and t.endswith("s"):  # crude plural strip (fr/en)
            t = t[:-1]
        out.append(t)
    return out


def content_tokens(text: str) -> list[str]:
    return [t for t in tokenize(text) if t not in _STOP and len(t) > 1]


class Retriever(Protocol):
    def search(self, query: str, k: int = 5) -> list[RetrievedChunk]: ...


class BM25Retriever:
    name = "bm25"

    def __init__(self, chunks: Sequence[Chunk]):
        self.chunks = list(chunks)
        self._tok = [tokenize(c.text) for c in self.chunks]
        self.bm25 = BM25Okapi(self._tok) if self._tok else None
        n = len(self.chunks)
        df: dict[str, int] = {}
        for toks in self._tok:
            for t in set(toks):
                df[t] = df.get(t, 0) + 1
        self._idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}

    MIN_MATCHED_TERMS = 2

    def coverage(self, query: str, chunk_idx: int) -> float:
        """IDF-weighted fraction of the query's content tokens found in the chunk (0..1). Used for abstention.

        Returns 0 when fewer than MIN_MATCHED_TERMS distinct content terms match (a single shared word is
        weak evidence), unless the query itself has only one content term."""
        q = content_tokens(query)
        if not q:
            return 0.0
        present = set(self._tok[chunk_idx])
        if len(set(q) & present) < min(self.MIN_MATCHED_TERMS, len(set(q))):
            return 0.0
        w = lambda t: self._idf.get(t, math.log(1 + self.bm25.corpus_size + 0.5) if self.bm25 else 1.0)  # noqa: E731
        tot = sum(w(t) for t in q)
        return sum(w(t) for t in q if t in present) / tot if tot else 0.0

    def search(self, query: str, k: int = 5) -> list[RetrievedChunk]:
        if not self.bm25:
            return []
        q = [t for t in tokenize(query) if t not in _STOP]
        if not q:
            return []
        scores = self.bm25.get_scores(q)
        # rank_bm25's IDF is <=0 for terms present in >= half of the chunks (tiny corpora!), so a `score > 0`
        # filter would drop genuine matches. Keep any chunk sharing at least one query term instead.
        qs = set(q)
        has_overlap = np.array([bool(qs & set(t)) for t in self._tok])
        order = [i for i in np.argsort(-scores) if has_overlap[i]][:k]
        return [RetrievedChunk(chunk=self.chunks[i], score=float(scores[i]), method="bm25") for i in order]


class InMemoryVectorStore:
    """Brute-force cosine store: the local fallback when Qdrant is unavailable."""

    def __init__(self):
        self.chunks: list[Chunk] = []
        self.matrix: np.ndarray | None = None

    def add(self, chunks: Sequence[Chunk], vectors: np.ndarray) -> None:
        self.chunks.extend(chunks)
        self.matrix = vectors if self.matrix is None else np.vstack([self.matrix, vectors])

    def query(self, vec: np.ndarray, k: int) -> list[tuple[Chunk, float]]:
        if self.matrix is None:
            return []
        sims = self.matrix @ vec
        top = np.argsort(-sims)[:k]
        return [(self.chunks[i], float(sims[i])) for i in top]

    def __len__(self) -> int:
        return len(self.chunks)


class QdrantStore:
    """Qdrant wrapper. url=None/':memory:' -> embedded in-process (no server); path -> local on-disk."""

    def __init__(self, collection: str, dim: int, url: str | None = None, api_key: str | None = None,
                 path: str | None = None):
        try:
            from qdrant_client import QdrantClient
            from qdrant_client.models import Distance, VectorParams
        except ImportError as e:  # pragma: no cover
            raise RetrievalError("pip install qdrant-client") from e
        if url and url != ":memory:":
            self.client = QdrantClient(url=url, api_key=api_key or None)
        elif path:
            self.client = QdrantClient(path=path)
        else:
            self.client = QdrantClient(":memory:")
        self.collection = collection
        if not self.client.collection_exists(collection):
            self.client.create_collection(collection, vectors_config=VectorParams(size=dim, distance=Distance.COSINE))
        self._chunks: dict[str, Chunk] = {}

    def add(self, chunks: Sequence[Chunk], vectors: np.ndarray) -> None:
        from qdrant_client.models import PointStruct
        pts = []
        for c, v in zip(chunks, vectors):
            pid = str(uuid.uuid5(uuid.NAMESPACE_URL, c.chunk_id))
            self._chunks[pid] = c
            pts.append(PointStruct(id=pid, vector=v.tolist(), payload=c.model_dump(mode="json")))
        self.client.upsert(self.collection, points=pts)

    def query(self, vec: np.ndarray, k: int) -> list[tuple[Chunk, float]]:
        res = self.client.query_points(self.collection, query=vec.tolist(), limit=k, with_payload=True).points
        return [(Chunk.model_validate(r.payload), float(r.score)) for r in res]

    def __len__(self) -> int:
        return self.client.count(self.collection).count


class DenseRetriever:
    name = "dense"

    def __init__(self, encoder, store=None):
        self.encoder = encoder
        # NB: `store or ...` would discard an empty store (it defines __len__ -> falsy)
        self.store = store if store is not None else InMemoryVectorStore()

    def index(self, chunks: Sequence[Chunk]) -> None:
        if chunks:
            self.store.add(chunks, self.encoder.encode([c.text for c in chunks]))

    def search(self, query: str, k: int = 5) -> list[RetrievedChunk]:
        vec = self.encoder.encode([query])[0]
        return [RetrievedChunk(chunk=c, score=s, method="dense") for c, s in self.store.query(vec, k)]


class HybridRetriever:
    """Fuse BM25 + dense. mode='rrf' (reciprocal rank fusion, default) or 'weighted' (min-max normalised)."""
    name = "hybrid"

    def __init__(self, bm25: BM25Retriever, dense: DenseRetriever, mode: str = "rrf", alpha: float = 0.5,
                 rrf_k: int = 60, pool: int = 20):
        self.bm25, self.dense, self.mode, self.alpha, self.rrf_k, self.pool = bm25, dense, mode, alpha, rrf_k, pool

    def search(self, query: str, k: int = 5) -> list[RetrievedChunk]:
        a, b = self.bm25.search(query, self.pool), self.dense.search(query, self.pool)
        fused: dict[str, float] = {}
        by_id: dict[str, Chunk] = {}
        if self.mode == "rrf":
            for lst in (a, b):
                for rank, r in enumerate(lst, 1):
                    fused[r.chunk.chunk_id] = fused.get(r.chunk.chunk_id, 0.0) + 1.0 / (self.rrf_k + rank)
                    by_id[r.chunk.chunk_id] = r.chunk
        else:
            def norm(lst):
                if not lst:
                    return {}
                s = np.array([r.score for r in lst])
                lo, hi = s.min(), s.max()
                return {r.chunk.chunk_id: (r.score - lo) / (hi - lo + 1e-9) for r in lst}
            na, nb = norm(a), norm(b)
            for r in a + b:
                by_id[r.chunk.chunk_id] = r.chunk
            for cid in by_id:
                fused[cid] = self.alpha * na.get(cid, 0.0) + (1 - self.alpha) * nb.get(cid, 0.0)
        ranked = sorted(fused.items(), key=lambda x: -x[1])[:k]
        return [RetrievedChunk(chunk=by_id[cid], score=s, method="hybrid") for cid, s in ranked]


class CrossEncoderReranker:
    """Optional reranker (sentence-transformers CrossEncoder). Lazy; needs a model download."""

    def __init__(self, model_name: str):
        self.model_name = model_name
        self._m = None

    def rerank(self, query: str, items: list[RetrievedChunk], k: int) -> list[RetrievedChunk]:
        if self._m is None:
            from sentence_transformers import CrossEncoder
            self._m = CrossEncoder(self.model_name)
        scores = self._m.predict([(query, r.chunk.text) for r in items])
        order = np.argsort(-np.asarray(scores))[:k]
        return [RetrievedChunk(chunk=items[i].chunk, score=float(scores[i]), method="rerank") for i in order]
