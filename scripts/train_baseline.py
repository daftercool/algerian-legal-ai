"""Train + evaluate intent baselines.

  python scripts/train_baseline.py --model tfidf            # CPU, no downloads (works offline)
  python scripts/train_baseline.py --model embedding        # needs HF model download
  python scripts/train_baseline.py --model zeroshot         # needs HF model download, no training
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from legalai.config import get_settings  # noqa: E402
from legalai.data.jsonl import load_jsonl  # noqa: E402
from legalai.evaluation.intent_eval import evaluate_intent_model  # noqa: E402
from legalai.nlp.classifiers import (EmbeddingIntentClassifier, SentenceEncoder,  # noqa: E402
                                     TfidfIntentClassifier, ZeroShotEmbeddingClassifier)
from legalai.schemas import IntentExample  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["tfidf", "embedding", "zeroshot"], default="tfidf")
    ap.add_argument("--data-dir", default=str(ROOT / "data" / "synthetic"))
    ap.add_argument("--encoder", default=get_settings().embedding_model)
    ap.add_argument("--out-model", default=None)
    args = ap.parse_args()

    d = Path(args.data_dir)
    train = load_jsonl(d / "intents_train.jsonl", IntentExample)
    val = load_jsonl(d / "intents_val.jsonl", IntentExample)
    test = load_jsonl(d / "intents_test.jsonl", IntentExample)
    reports = ROOT / "reports"

    if args.model == "tfidf":
        model = TfidfIntentClassifier().fit([r.text for r in train], [r.label.value for r in train])
        out = Path(args.out_model or get_settings().models_path / "intent_tfidf.joblib")
        model.save(out)
        tag = "tfidf"
    elif args.model == "embedding":
        model = EmbeddingIntentClassifier(SentenceEncoder(args.encoder)).fit(
            [r.text for r in train], [r.label.value for r in train])
        out = Path(args.out_model or get_settings().models_path / "intent_embed.joblib")
        model.save(out)
        tag = "embedding"
    else:
        model, out, tag = ZeroShotEmbeddingClassifier(SentenceEncoder(args.encoder)), None, "zeroshot"

    summary = {}
    for name, rows in [("val", val), ("test", test)]:
        res = evaluate_intent_model(model, rows, name, reports_dir=reports, tag=tag)
        summary[name] = {"accuracy": res["metrics"]["accuracy"], "macro_f1": res["metrics"]["macro_f1"],
                         "n": res["metrics"]["n"]}
        print(f"[{model.name}] {name}: acc={res['metrics']['accuracy']:.3f} "
              f"macroF1={res['metrics']['macro_f1']:.3f} n={res['metrics']['n']} "
              f"p50={res['latency']['p50_ms']:.2f}ms")
    if out:
        print("saved model ->", out)
    (reports / f"{tag}_summary.json").write_text(json.dumps(
        {"model": model.name, "train_n": len(train), "data": "SYNTHETIC starter set", **summary}, indent=2))


if __name__ == "__main__":
    main()
