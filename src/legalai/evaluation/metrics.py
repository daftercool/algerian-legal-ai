"""Classification, retrieval, citation, abstention metrics + latency/memory tracking."""
from __future__ import annotations

import resource
import time
from collections import defaultdict
from contextlib import contextmanager
from typing import Iterable, Sequence

import numpy as np
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support)


# ---------- classification ----------
def classification_report_dict(y_true: Sequence[str], y_pred: Sequence[str], labels: Sequence[str]) -> dict:
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=list(labels), zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(np.mean(p)),
        "macro_recall": float(np.mean(r)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=list(labels), average="macro", zero_division=0)),
        "n": len(y_true),
        "per_class": {l: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(s[i])}
                      for i, l in enumerate(labels)},
    }


def confusion(y_true: Sequence[str], y_pred: Sequence[str], labels: Sequence[str]) -> dict:
    cm = confusion_matrix(y_true, y_pred, labels=list(labels))
    return {"labels": list(labels), "matrix": cm.tolist()}


def per_group_metrics(y_true: Sequence[str], y_pred: Sequence[str], groups: Sequence[str],
                      labels: Sequence[str]) -> dict[str, dict]:
    """Language-specific (or any subgroup) metrics. Subgroups with n<5 are flagged as unreliable."""
    idx: dict[str, list[int]] = defaultdict(list)
    for i, g in enumerate(groups):
        idx[g].append(i)
    out = {}
    for g, ii in sorted(idx.items()):
        yt = [y_true[i] for i in ii]
        yp = [y_pred[i] for i in ii]
        out[g] = {"n": len(ii), "accuracy": float(accuracy_score(yt, yp)),
                  "macro_f1": float(f1_score(yt, yp, labels=list(labels), average="macro", zero_division=0)),
                  "low_sample_warning": len(ii) < 5}
    return out


def error_analysis(texts: Sequence[str], y_true: Sequence[str], y_pred: Sequence[str],
                   langs: Sequence[str] | None = None, confidences: Sequence[float] | None = None) -> list[dict]:
    errs = []
    for i, (t, a, b) in enumerate(zip(texts, y_true, y_pred)):
        if a != b:
            errs.append({"text": t, "true": a, "pred": b,
                         "language": langs[i] if langs else None,
                         "confidence": round(float(confidences[i]), 4) if confidences is not None else None})
    return errs


def errors_to_markdown(errs: list[dict], title: str) -> str:
    lines = [f"# {title}", "", f"Total errors: {len(errs)}", ""]
    if errs:
        lines += ["| lang | true | pred | conf | text |", "|---|---|---|---|---|"]
        for e in errs:
            lines.append(f"| {e['language']} | {e['true']} | {e['pred']} | {e['confidence']} | {e['text'].replace('|', '/')} |")
    return "\n".join(lines) + "\n"


# ---------- retrieval ----------
def recall_at_k(ranked_ids: Sequence[Sequence[str]], relevant: Sequence[set[str]], k: int) -> float:
    """Fraction of queries with >=1 relevant id in the top-k (hit-rate form of Recall@K)."""
    if not ranked_ids:
        return 0.0
    hits = sum(1 for r, rel in zip(ranked_ids, relevant) if rel and set(r[:k]) & rel)
    denom = sum(1 for rel in relevant if rel)
    return hits / denom if denom else 0.0


def mrr(ranked_ids: Sequence[Sequence[str]], relevant: Sequence[set[str]]) -> float:
    total, n = 0.0, 0
    for r, rel in zip(ranked_ids, relevant):
        if not rel:
            continue
        n += 1
        for rank, cid in enumerate(r, 1):
            if cid in rel:
                total += 1.0 / rank
                break
    return total / n if n else 0.0


def citation_precision(cited: Sequence[Sequence[str]], relevant: Sequence[set[str]]) -> float:
    """Of all cited ids over answered queries, fraction that are gold-relevant."""
    tot = ok = 0
    for c, rel in zip(cited, relevant):
        for cid in c:
            tot += 1
            ok += cid in rel
    return ok / tot if tot else 0.0


def abstention_metrics(abstained: Sequence[bool], answerable: Sequence[bool]) -> dict:
    """Correct abstention = abstain on unanswerable. Hallucination proxy = answered while unanswerable."""
    a = np.array(abstained, dtype=bool)
    ans = np.array(answerable, dtype=bool)
    n_un = int((~ans).sum())
    n_ans = int(ans.sum())
    return {
        "n_answerable": n_ans, "n_unanswerable": n_un,
        "abstention_precision": float((a & ~ans).sum() / a.sum()) if a.sum() else None,
        "abstention_recall": float((a & ~ans).sum() / n_un) if n_un else None,
        "over_abstention_rate": float((a & ans).sum() / n_ans) if n_ans else None,
        "unsupported_answer_rate": float((~a & ~ans).sum() / n_un) if n_un else None,
    }


# ---------- latency / memory ----------
def peak_rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0  # Linux: KB


@contextmanager
def track(stats: dict):
    """with track(stats): ... -> stats['latency_ms'], stats['peak_rss_mb']."""
    t0 = time.perf_counter()
    try:
        yield
    finally:
        stats["latency_ms"] = (time.perf_counter() - t0) * 1000
        stats["peak_rss_mb"] = peak_rss_mb()


def latency_summary(ms: Iterable[float]) -> dict:
    a = np.array(list(ms), dtype=float)
    if a.size == 0:
        return {}
    return {"mean_ms": float(a.mean()), "p50_ms": float(np.percentile(a, 50)),
            "p95_ms": float(np.percentile(a, 95)), "n": int(a.size)}
