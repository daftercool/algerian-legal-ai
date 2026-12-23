"""Legal-aware chunking: one chunk per article when articles are detected; otherwise paragraph windows.

Long articles are split on sentence boundaries with overlap, keeping article_number on every piece so
citations stay precise. Every chunk carries doc_id + char offsets for traceability.
"""
from __future__ import annotations

import re

from ..schemas import Chunk, ExtractedDocument

_SENT = re.compile(r"(?<=[\.\!\?؟؛;])\s+")


def _split_long(text: str, max_chars: int, overlap_sents: int) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    sents = [s for s in _SENT.split(text) if s.strip()]
    out, cur = [], []
    for s in sents:
        if cur and sum(len(x) + 1 for x in cur) + len(s) > max_chars:
            out.append(" ".join(cur))
            cur = cur[-overlap_sents:] if overlap_sents else []
        cur.append(s)
    if cur:
        out.append(" ".join(cur))
    # hard split any single oversize sentence
    final = []
    for piece in out:
        while len(piece) > max_chars * 1.5:
            final.append(piece[:max_chars])
            piece = piece[max_chars:]
        final.append(piece)
    return final


def chunk_document(doc: ExtractedDocument, *, max_chars: int = 900, overlap_sents: int = 1,
                   strategy: str = "legal") -> list[Chunk]:
    """strategy: 'legal' (article-aware, falls back to paragraphs) | 'fixed' (plain windows; for ablations)."""
    m = doc.metadata
    base_meta = {"title": m.title, "doc_type": m.doc_type, "language": m.language.value, "source_path": m.source_path}
    chunks: list[Chunk] = []

    def add(text: str, art: str | None, start: int) -> None:
        text = text.strip()
        if not text:
            return
        i = len(chunks)
        cid = f"{m.doc_id}:{'art' + art if art else 'p'}:{i}"
        chunks.append(Chunk(chunk_id=cid, doc_id=m.doc_id, text=text, article_number=art, chunk_index=i,
                            char_start=start, char_end=start + len(text), is_synthetic=m.is_synthetic,
                            metadata=dict(base_meta)))

    if strategy == "legal" and doc.articles:
        pos = 0
        for a in doc.articles:
            start = doc.text.find(a.text[:40], pos)
            start = pos if start < 0 else start
            pos = start
            for piece in _split_long(a.text, max_chars, overlap_sents):
                add(piece, a.number, start)
        return chunks

    # fallback: paragraph packing
    paras = [p for p in re.split(r"\n\s*\n|\n", doc.text) if p.strip()]
    buf, buf_start, cursor = "", 0, 0
    for p in paras:
        idx = doc.text.find(p, cursor)
        cursor = idx + len(p) if idx >= 0 else cursor
        if buf and len(buf) + len(p) + 1 > max_chars:
            for piece in _split_long(buf, max_chars, overlap_sents):
                add(piece, None, buf_start)
            buf, buf_start = "", max(idx, 0)
        if not buf:
            buf_start = max(idx, 0)
        buf = f"{buf}\n{p}".strip()
    if buf:
        for piece in _split_long(buf, max_chars, overlap_sents):
            add(piece, None, buf_start)
    return chunks
