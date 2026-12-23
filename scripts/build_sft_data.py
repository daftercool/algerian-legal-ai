"""Build data/processed/sft_{train,val}.jsonl with a DOCUMENT-LEVEL split (no chunk of a doc crosses splits).

  python scripts/build_sft_data.py --source teacher    # from Gemini teacher rows (needs generate_teacher_data.py first)
  python scripts/build_sft_data.py --source template   # PIPELINE-TEST ONLY: trivial template Q/A from chunks

`template` rows are NOT useful training data (they teach a format, not law). They exist so the training code can be
exercised end-to-end without credentials. They are flagged template_generated=True.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from legalai.data.jsonl import load_jsonl, split_documents, write_jsonl  # noqa: E402
from legalai.schemas import Chunk  # noqa: E402
from legalai.training.formatter import REFUSAL  # noqa: E402


def template_rows(chunks: list[Chunk]) -> list[dict]:
    rows = []
    for c in chunks:
        if not c.article_number:
            continue
        rows.append({"instruction": f"Que dit l'article {c.article_number} ?", "language": "fr", "context": c.text,
                     "response": f"{c.text} [1]", "answerable": True, "source_doc_id": c.doc_id,
                     "source_chunk_id": c.chunk_id, "template_generated": True, "is_synthetic": c.is_synthetic})
        rows.append({"instruction": "Quelle est la capitale de la France ?", "language": "fr", "context": c.text,
                     "response": REFUSAL["fr"], "answerable": False, "source_doc_id": c.doc_id,
                     "source_chunk_id": c.chunk_id, "template_generated": True, "is_synthetic": c.is_synthetic})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["teacher", "template"], required=True)
    ap.add_argument("--chunks", default=str(ROOT / "data/processed/chunks.jsonl"))
    ap.add_argument("--teacher", default=str(ROOT / "data/synthetic/teacher_dataset.jsonl"))
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    if a.source == "teacher":
        rows = [json.loads(l) for l in open(a.teacher, encoding="utf-8") if l.strip()]
        unreviewed = sum(1 for r in rows if not r.get("human_reviewed"))
        if unreviewed:
            print(f"WARNING: {unreviewed}/{len(rows)} teacher rows are not human-reviewed.")
    else:
        rows = template_rows(load_jsonl(Path(a.chunks), Chunk))
    doc_ids = sorted({r["source_doc_id"] for r in rows})
    sp = split_documents(doc_ids, val=0.34, test=0.0, seed=a.seed) if len(doc_ids) > 2 else {"train": doc_ids[:1], "val": doc_ids[1:]}
    out = ROOT / "data/processed"
    tr = [r for r in rows if r["source_doc_id"] in set(sp["train"])]
    va = [r for r in rows if r["source_doc_id"] in set(sp["val"])]
    write_jsonl(out / "sft_train.jsonl", tr)
    write_jsonl(out / "sft_val.jsonl", va)
    print(f"docs: train={len(sp['train'])} val={len(sp['val'])} | rows: train={len(tr)} val={len(va)}")


if __name__ == "__main__":
    main()
