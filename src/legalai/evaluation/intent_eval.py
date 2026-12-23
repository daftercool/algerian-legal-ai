"""Evaluate any IntentModel on a JSONL split and write metrics / confusion matrix / error analysis."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from ..schemas import Intent, IntentExample
from .metrics import (classification_report_dict, confusion, error_analysis, errors_to_markdown,
                      latency_summary, peak_rss_mb, per_group_metrics)

LABELS = [i.value for i in Intent]


def evaluate_intent_model(model, rows: list[IntentExample], split_name: str, *, reports_dir: Path,
                          tag: str) -> dict:
    texts = [r.text for r in rows]
    y_true = [r.label.value for r in rows]
    langs = [r.language.value for r in rows]

    per_item_ms = []
    probs_all = []
    for t in texts:  # per-item timing = realistic single-request latency
        t0 = time.perf_counter()
        probs_all.append(model.predict_proba([t])[0])
        per_item_ms.append((time.perf_counter() - t0) * 1000)
    P = np.vstack(probs_all)
    cls = list(model.classes_)
    y_pred = [cls[i] for i in P.argmax(1)]
    conf = P.max(1)

    result = {
        "model": model.name, "split": split_name, "data_is_synthetic": all(r.synthetic for r in rows),
        "metrics": classification_report_dict(y_true, y_pred, LABELS),
        "by_language": per_group_metrics(y_true, y_pred, langs, LABELS),
        "confusion": confusion(y_true, y_pred, LABELS),
        "latency": latency_summary(per_item_ms),
        "peak_rss_mb": round(peak_rss_mb(), 1),
    }
    errs = error_analysis(texts, y_true, y_pred, langs, conf)
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / f"{tag}_{split_name}_metrics.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    (reports_dir / f"error_analysis_{tag}_{split_name}.md").write_text(
        errors_to_markdown(errs, f"Error analysis: {model.name} / {split_name} (SYNTHETIC data)"), encoding="utf-8")
    return result
