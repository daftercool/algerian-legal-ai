"""Retrieval + answer-level evaluation of a RAGPipeline against a benchmark JSONL."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable, Optional

from .metrics import (abstention_metrics, citation_precision, latency_summary, mrr, peak_rss_mb, recall_at_k)


def load_benchmark(path: Path) -> list[dict]:
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def gold_chunk_ids(pipe, gold: list[dict]) -> set[str]:
    """Gold = any chunk whose character span overlaps the gold article's span (works for every chunking strategy)."""
    out = set()
    for g in gold:
        span = pipe.article_spans.get((g["title"], str(g["article"])))
        if not span:
            continue
        doc_id, s, e = span
        for c in pipe.chunks:
            if c.doc_id == doc_id and c.char_start < e and c.char_end > s:
                out.add(c.chunk_id)
    return out


def evaluate_rag(pipe, bench: list[dict], *, method: str = "bm25", k: int = 5,
                 faithfulness_fn: Optional[Callable[[str, str, list[str]], float]] = None) -> dict:
    """faithfulness_fn(query, answer, context_chunks)->[0,1] is the pluggable faithfulness interface
    (e.g. an LLM judge via the Gemini module). If None, faithfulness is reported as null (NOT computed)."""
    ranked, rel, cited, abst, ans_flags, lat, by_lang = [], [], [], [], [], [], {}
    faith = []
    for row in bench:
        t0 = time.perf_counter()
        resp = pipe.answer(row["query"], k=k, method=method)
        lat.append((time.perf_counter() - t0) * 1000)
        retrieved = pipe.retrieve(row["query"], k, method)
        ranked.append([r.chunk.chunk_id for r in retrieved])
        gold = gold_chunk_ids(pipe, row["gold"]) if row["answerable"] else set()
        rel.append(gold)
        cited.append([c.chunk_id for c in resp.citations] if not resp.abstained else [])
        abst.append(resp.abstained)
        ans_flags.append(bool(row["answerable"]))
        by_lang.setdefault(row["language"], []).append(
            (bool(rel[-1] & set(ranked[-1][:k])) if row["answerable"] else None, resp.abstained, row["answerable"]))
        if faithfulness_fn and not resp.abstained:
            faith.append(faithfulness_fn(row["query"], resp.answer, [r.chunk.text for r in retrieved[:3]]))

    answered_idx = [i for i, a in enumerate(abst) if not a]
    lang_metrics = {}
    for lg, items in by_lang.items():
        ans = [x for x in items if x[2]]
        lang_metrics[lg] = {
            "n": len(items),
            "hit@k_answerable": (sum(1 for x in ans if x[0]) / len(ans)) if ans else None,
            "abstain_rate": sum(1 for x in items if x[1]) / len(items),
        }
    return {
        "method": method, "k": k, "n_queries": len(bench),
        f"recall@{k}": recall_at_k(ranked, rel, k), "recall@1": recall_at_k(ranked, rel, 1),
        "mrr": mrr(ranked, rel),
        "citation_precision": citation_precision([cited[i] for i in answered_idx if rel[i]],
                                                 [rel[i] for i in answered_idx if rel[i]]),
        "abstention": abstention_metrics(abst, ans_flags),
        "by_language": lang_metrics,
        "faithfulness": (sum(faith) / len(faith)) if faith else None,
        "faithfulness_note": None if faith else "not computed: no faithfulness_fn supplied (pending)",
        "latency": latency_summary(lat), "peak_rss_mb": round(peak_rss_mb(), 1),
        "benchmark_is_synthetic": all(r.get("synthetic") for r in bench),
    }
