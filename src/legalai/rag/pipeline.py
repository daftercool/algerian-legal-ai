"""End-to-end RAG pipeline. Works with no LLM, no Gemini, no Qdrant server and no model download (BM25 + extractive)."""
from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Callable, Optional, Sequence

from ..data.extraction import process_file
from ..data.jsonl import load_jsonl, write_jsonl
from ..logging_utils import get_logger
from ..nlp.normalize import detect_language
from ..schemas import Chunk, Citation, ExtractedDocument, Language, RAGQueryResponse, RetrievedChunk
from .chunking import chunk_document
from .retrievers import (BM25Retriever, CrossEncoderReranker, DenseRetriever, HybridRetriever, content_tokens)

log = get_logger(__name__)

ABSTAIN_MESSAGES = {
    Language.ARABIC: "لا تتوفر لدي في الوثائق المتاحة معلومات كافية للإجابة عن هذا السؤال بشكل موثوق.",
    Language.DARJA: "ما لقيتش في الوثائق لي عندي معلومات كافية باش نجاوبك على هاذ السؤال.",
    Language.ARABIZI: "ma lqitch fel wtha2eq li 3andi ma3loumat kafya bach njawbek 3la had essou2el.",
    Language.FRENCH: "Les documents disponibles ne contiennent pas assez d'informations pour répondre de manière fiable.",
    Language.ENGLISH: "The available documents do not contain enough information to answer this reliably.",
    Language.UNKNOWN: "The available documents do not contain enough information to answer this reliably.",
}
_SENT = re.compile(r"(?<=[\.\!\?؟؛])\s+")


class ExtractiveGenerator:
    """No-LLM grounded 'generator': returns the most query-relevant sentences verbatim, with [n] markers."""
    name = "extractive"

    def generate(self, query: str, retrieved: Sequence[RetrievedChunk], language: Language) -> str:
        q = set(content_tokens(query))
        picks: list[tuple[float, int, str]] = []
        for n, r in enumerate(retrieved[:3], 1):
            for s in _SENT.split(r.chunk.text):
                s = s.strip()
                if not s:
                    continue
                overlap = len(q & set(content_tokens(s)))
                picks.append((overlap, n, s))
        picks.sort(key=lambda x: (-x[0], x[1]))
        best = [p for p in picks if p[0] > 0][:2] or picks[:1]
        return " ".join(f"{s} [{n}]" for _, n, s in best)


class LLMGenerator:
    """Wraps any `generate(prompt)->str` callable (HFGenerator.generate, a Gemini wrapper, ...)."""

    def __init__(self, fn: Callable[[str], str], name: str = "llm"):
        self.fn, self.name = fn, name

    def generate(self, query: str, retrieved: Sequence[RetrievedChunk], language: Language) -> str:
        return self.fn(build_prompt(query, retrieved, language))


def build_context(retrieved: Sequence[RetrievedChunk], max_chars: int = 3500) -> str:
    parts, used = [], 0
    for n, r in enumerate(retrieved, 1):
        c = r.chunk
        label = f"[{n}] {c.metadata.get('title', c.doc_id)}" + (f", article {c.article_number}" if c.article_number else "")
        if c.is_synthetic:
            label += " (SYNTHETIC TEST DOCUMENT)"
        block = f"{label}\n{c.text}"
        if used + len(block) > max_chars:
            break
        parts.append(block)
        used += len(block)
    return "\n\n".join(parts)


def build_prompt(query: str, retrieved: Sequence[RetrievedChunk], language: Language) -> str:
    return (
        "You are a legal information assistant. Answer ONLY from the numbered sources below, "
        "cite them as [n], answer in the user's language, and if the sources do not contain the answer, "
        "say you cannot answer. This is legal information, not legal advice.\n\n"
        f"SOURCES:\n{build_context(retrieved)}\n\nQUESTION ({language.value}): {query}\nANSWER:"
    )


def to_citation(r: RetrievedChunk) -> Citation:
    c = r.chunk
    return Citation(chunk_id=c.chunk_id, doc_id=c.doc_id, title=str(c.metadata.get("title", "")),
                    article_number=c.article_number, score=round(r.score, 4), snippet=c.text[:200],
                    is_synthetic=c.is_synthetic)


class RAGPipeline:
    def __init__(self, *, encoder=None, store=None, generator=None, reranker: Optional[CrossEncoderReranker] = None,
                 abstain_threshold: float = 0.15, chunk_max_chars: int = 900, chunk_strategy: str = "legal",
                 fusion: str = "rrf"):
        self.encoder, self.store = encoder, store
        self.generator = generator or ExtractiveGenerator()
        self.reranker = reranker
        self.abstain_threshold = abstain_threshold
        self.chunk_max_chars, self.chunk_strategy, self.fusion = chunk_max_chars, chunk_strategy, fusion
        self.chunks: list[Chunk] = []
        self.docs: dict[str, dict] = {}
        # (title, article_number) -> (doc_id, char_start, char_end): strategy-independent gold lookup
        self.article_spans: dict[tuple[str, str], tuple[str, int, int]] = {}
        self.bm25: BM25Retriever | None = None
        self.dense: DenseRetriever | None = None

    # ---- ingestion ----
    def add_document(self, doc: ExtractedDocument) -> int:
        new = chunk_document(doc, max_chars=self.chunk_max_chars, strategy=self.chunk_strategy)
        self.chunks.extend(new)
        self.docs[doc.metadata.doc_id] = doc.metadata.model_dump(mode="json")
        pos = 0
        for a in doc.articles:
            s = doc.text.find(a.text[:40], pos)
            if s >= 0:
                pos = s
                self.article_spans[(doc.metadata.title, str(a.number))] = (doc.metadata.doc_id, s, s + len(a.text))
        return len(new)

    def add_file(self, path: Path, *, is_synthetic: bool = False, doc_type: str = "unknown",
                 title: str | None = None) -> int:
        return self.add_document(process_file(path, is_synthetic=is_synthetic, doc_type=doc_type, title=title))

    def build_index(self) -> None:
        self.bm25 = BM25Retriever(self.chunks)
        self.dense = None
        if self.encoder is not None:
            self.dense = DenseRetriever(self.encoder, self.store)
            self.dense.index(self.chunks)

    def save_chunks(self, path: Path) -> int:
        return write_jsonl(path, self.chunks)

    def load_chunks(self, path: Path) -> int:
        self.chunks = load_jsonl(path, Chunk)
        self.build_index()
        return len(self.chunks)

    # ---- retrieval ----
    def retriever(self, method: str):
        if self.bm25 is None:
            self.build_index()
        if method == "bm25" or (method in ("dense", "hybrid") and self.dense is None):
            if method != "bm25":
                log.warning("No dense encoder configured; falling back to BM25 for method=%s", method)
            return self.bm25
        if method == "dense":
            return self.dense
        return HybridRetriever(self.bm25, self.dense, mode=self.fusion)

    def retrieve(self, query: str, k: int = 5, method: str = "hybrid") -> list[RetrievedChunk]:
        r = self.retriever(method)
        pool = k * 4 if self.reranker else k
        res = r.search(query, pool)
        if self.reranker and res:
            res = self.reranker.rerank(query, res, k)
        return res[:k]

    def confidence(self, query: str, retrieved: Sequence[RetrievedChunk]) -> float:
        """Evidence score in [0,1]: IDF-weighted query-term coverage of the best retrieved chunk(s)."""
        if not retrieved or self.bm25 is None:
            return 0.0
        idx = {c.chunk_id: i for i, c in enumerate(self.bm25.chunks)}
        return max((self.bm25.coverage(query, idx[r.chunk.chunk_id]) for r in retrieved[:3]
                    if r.chunk.chunk_id in idx), default=0.0)

    # ---- answering ----
    def answer(self, query: str, *, k: int = 5, method: str = "hybrid", generator=None) -> RAGQueryResponse:
        t0 = time.perf_counter()
        lang, _ = detect_language(query)
        retrieved = self.retrieve(query, k, method)
        conf = self.confidence(query, retrieved)
        gen = generator or self.generator
        if not retrieved or conf < self.abstain_threshold:
            return RAGQueryResponse(
                answer=ABSTAIN_MESSAGES.get(lang, ABSTAIN_MESSAGES[Language.UNKNOWN]), abstained=True,
                confidence=round(conf, 4), citations=[], method=method, generator=gen.name, language=lang,
                latency_ms=(time.perf_counter() - t0) * 1000)
        text = gen.generate(query, retrieved, lang)
        if any(r.chunk.is_synthetic for r in retrieved[:3]):
            text += "\n\n[Note: answer drawn from a SYNTHETIC test document, not real legislation.]"
        return RAGQueryResponse(
            answer=text, abstained=False, confidence=round(conf, 4), citations=[to_citation(r) for r in retrieved[:3]],
            method=method, generator=gen.name, language=lang, latency_ms=(time.perf_counter() - t0) * 1000)
