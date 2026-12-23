"""Ingest the corpus (default: SYNTHETIC fixture), evaluate retrieval ablations, save the chunk index.

  python scripts/ingest_and_eval_rag.py                              # BM25 only, no downloads
  python scripts/ingest_and_eval_rag.py --dense                      # also dense+hybrid (needs HF model download)
  python scripts/ingest_and_eval_rag.py --corpus data/raw --real     # real documents (not synthetic)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from legalai.config import get_settings  # noqa: E402
from legalai.evaluation.rag_eval import evaluate_rag, load_benchmark  # noqa: E402
from legalai.rag.pipeline import RAGPipeline  # noqa: E402


def build(corpus: Path, synthetic: bool, **kw) -> RAGPipeline:
    p = RAGPipeline(abstain_threshold=get_settings().abstain_threshold, **kw)
    files = sorted(f for f in corpus.glob("*") if f.suffix.lower() in {".pdf", ".docx", ".txt", ".md"})
    for f in files:
        p.add_file(f, is_synthetic=synthetic)
    p.build_index()
    return p


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default=str(ROOT / "data/synthetic/corpus"))
    ap.add_argument("--benchmark", default=str(ROOT / "data/benchmarks/retrieval_fixture.jsonl"))
    ap.add_argument("--real", action="store_true", help="corpus is real (not synthetic)")
    ap.add_argument("--dense", action="store_true")
    ap.add_argument("--k", type=int, default=3)
    args = ap.parse_args()
    bench = load_benchmark(Path(args.benchmark))
    results = {}

    for strat in ("legal", "fixed"):
        pipe = build(Path(args.corpus), not args.real, chunk_strategy=strat, chunk_max_chars=400)
        res = evaluate_rag(pipe, bench, method="bm25", k=args.k)
        results[f"bm25/{strat}-chunking"] = res
        print(f"bm25/{strat:5s} n_chunks={len(pipe.chunks):3d} recall@{args.k}={res[f'recall@{args.k}']:.3f} "
              f"mrr={res['mrr']:.3f} cite_prec={res['citation_precision']:.3f} "
              f"abst_recall={res['abstention']['abstention_recall']} over_abst={res['abstention']['over_abstention_rate']}")
        if strat == "legal":
            pipe.save_chunks(get_settings().data_path / "processed" / "chunks.jsonl")

    if args.dense:
        from legalai.nlp.classifiers import SentenceEncoder
        enc = SentenceEncoder(get_settings().embedding_model)
        pipe = build(Path(args.corpus), not args.real, encoder=enc, chunk_max_chars=400)
        for m in ("dense", "hybrid"):
            results[m] = evaluate_rag(pipe, bench, method=m, k=args.k)
            print(m, {k: v for k, v in results[m].items() if k in (f"recall@{args.k}", "mrr")})
    else:
        results["dense"] = results["hybrid"] = {"status": "PENDING: run with --dense (needs HF model download)"}

    out = ROOT / "reports" / "rag_retrieval_results.json"
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()
