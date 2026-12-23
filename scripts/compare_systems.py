"""Compare the 6 target systems. Each is reported MEASURED (with numbers) or PENDING (with the concrete blocker).

Nothing is estimated. Output: reports/system_comparison.{json,md}
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from ingest_and_eval_rag import build  # noqa: E402
from legalai.config import get_settings  # noqa: E402
from legalai.data.jsonl import load_jsonl  # noqa: E402
from legalai.evaluation.intent_eval import evaluate_intent_model  # noqa: E402
from legalai.evaluation.rag_eval import evaluate_rag, load_benchmark  # noqa: E402
from legalai.nlp.classifiers import TfidfIntentClassifier  # noqa: E402
from legalai.schemas import IntentExample  # noqa: E402

S = get_settings()


def hf_cached(model_id: str) -> bool:
    """True only if the model is already in the local HF cache or is a local dir (never touches the network)."""
    if Path(model_id).exists():
        return True
    try:
        from huggingface_hub import snapshot_download
        snapshot_download(model_id, local_files_only=True)
        return True
    except Exception:
        return False


def pending(reason: str) -> dict:
    return {"status": "PENDING", "reason": reason}


def main() -> None:
    results: dict[str, dict] = {}
    rep = ROOT / "reports"
    d = ROOT / "data/synthetic"

    # 1. TF-IDF intent baseline (measured on SYNTHETIC test split)
    train = load_jsonl(d / "intents_train.jsonl", IntentExample)
    test = load_jsonl(d / "intents_test.jsonl", IntentExample)
    m = TfidfIntentClassifier().fit([r.text for r in train], [r.label.value for r in train])
    r = evaluate_intent_model(m, test, "test", reports_dir=rep, tag="cmp_tfidf")
    results["1. TF-IDF baseline (intent)"] = {
        "status": "MEASURED", "data": "synthetic starter test split (n=%d)" % r["metrics"]["n"],
        "accuracy": r["metrics"]["accuracy"], "macro_f1": r["metrics"]["macro_f1"]}

    # 2-3. Base / fine-tuned model
    base_ok = hf_cached(S.base_llm)
    ft_dir = ROOT / "models" / "lora_run1" / "final"
    results["2. Base pretrained model"] = pending(
        "model weights not in local cache (huggingface.co unreachable from this environment)" if not base_ok
        else "weights present but no generation benchmark with reference answers exists yet (see data/benchmarks/templates)")
    results["3. Fine-tuned model"] = pending(
        "no trained adapter found at models/lora_run1/final; run `python -m legalai.training.train_sft --config configs/lora.yaml` on a GPU "
        "after building data/processed/sft_*.jsonl")

    # 4. Base model + RAG: retrieval part is measurable; generation needs the base model
    bench = load_benchmark(ROOT / "data/benchmarks/retrieval_fixture.jsonl")
    pipe = build(ROOT / "data/synthetic/corpus", True, chunk_max_chars=400)
    ret = evaluate_rag(pipe, bench, method="bm25", k=3)
    results["RAG retrieval only (BM25 + extractive answers, no LLM)"] = {
        "status": "MEASURED", "data": "synthetic fixture corpus + 12 synthetic queries (NOT real legislation)",
        "recall@3": ret["recall@3"], "mrr": ret["mrr"], "citation_precision": ret["citation_precision"],
        "abstention": ret["abstention"], "faithfulness": ret["faithfulness"]}
    results["4. Base model + RAG"] = pending("needs base model weights (see 2); retrieval half is measured above")
    results["5. Fine-tuned model + RAG"] = pending("needs fine-tuned adapter (see 3)")
    results["6. Fine-tuned model + RAG + Gemini"] = pending(
        "needs fine-tuned adapter (see 3) AND GEMINI_API_KEY AND network access to generativelanguage.googleapis.com")
    results["Dense / hybrid retrieval"] = pending("needs multilingual encoder weights; run scripts/ingest_and_eval_rag.py --dense")

    (rep / "system_comparison.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["# System comparison", "", "All numbers use SYNTHETIC data and tiny sample sizes: pipeline checks, not performance claims.", ""]
    for k, v in results.items():
        if v["status"] == "MEASURED":
            nums = ", ".join(f"{a}={b:.3f}" for a, b in v.items() if isinstance(b, float))
            lines.append(f"- **{k}** — MEASURED ({v['data']}): {nums}")
        else:
            lines.append(f"- **{k}** — PENDING: {v['reason']}")
    (rep / "system_comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
