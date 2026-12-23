# Next steps (exact commands)

Resume: `cd algerian-legal-ai && pip install -r requirements.txt -r requirements-optional.txt && python -m pytest tests -q`

## 1. Highest priority: real data
Put real, public Algerian legal texts (PDF/DOCX) in `data/raw/`, then:
```bash
python scripts/ingest_and_eval_rag.py --corpus data/raw --real --benchmark <your real benchmark.jsonl>
```
Fill `data/benchmarks/templates/*.jsonl` (≥100 rows/variety, 2 annotators, report kappa) per `docs/ANNOTATION_GUIDELINES.md`.
Without this, no number in this repo means anything about real performance.

## 2. Run the blocked baselines (needs huggingface.co access)
```bash
python scripts/train_baseline.py --model embedding
python scripts/train_baseline.py --model zeroshot
python scripts/ingest_and_eval_rag.py --dense
python scripts/compare_systems.py
```
Then re-tune `ABSTAIN_THRESHOLD` on a held-out set (not the eval set).

## 3. Gemini (needs GEMINI_API_KEY in `.env` and network)
```bash
python scripts/generate_teacher_data.py --max-chunks 50
# human-review rows, set "human_reviewed": true, then:
python scripts/build_sft_data.py --source teacher
```
Then plug `GeminiService().faithfulness_fn()` into `evaluate_rag(..., faithfulness_fn=...)`.

## 4. Fine-tuning (GPU)
```bash
python -m legalai.training.train_sft --config configs/lora.yaml  --dry-run
python -m legalai.training.train_sft --config configs/lora.yaml
python -m legalai.training.train_sft --config configs/qlora.yaml
python -m legalai.training.train_sft --config configs/full_ft.yaml   # experimental
mlflow ui --backend-store-uri sqlite:///mlflow.db
```
Then add a generation-eval script for base vs fine-tuned (`HFGenerator(model, adapter_path=...)` + `LLMGenerator`).

## 5. Remaining engineering
OCR for scanned PDFs; fairness/privacy evaluation; API auth + rate limiting; reranker test with a real cross-encoder; swap the heuristic language ID for a trained model once real Darja/Arabizi data exists.
