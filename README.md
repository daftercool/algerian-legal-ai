# Algerian Legal AI (research prototype)

Multilingual (Arabic / Darja / Arabizi / French / English) legal **information** assistant: NLP baselines, a modular
RAG pipeline with citations and abstention, an optional Gemini teacher module, LoRA/QLoRA training preparation,
an evaluation framework and a FastAPI service. **Not legal advice.**

> **Data status:** the repo ships **no real Algerian legislation**. All bundled data (`data/synthetic/`,
> `data/benchmarks/retrieval_fixture.jsonl`) is **synthetic** and flagged `synthetic: true`. Metrics from it validate
> the pipeline only; they are not performance claims. See `IMPLEMENTATION_STATUS.md` for what is measured vs pending.

## Install
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt                 # core: CPU only, enough for tests/baseline/BM25-RAG/API
pip install -r requirements-optional.txt        # dense embeddings, Qdrant, Gemini, PEFT/TRL/MLflow (torch is large)
cp .env.example .env                            # add GEMINI_API_KEY etc. if you have them
```
Tested versions: `docs/TESTED_VERSIONS.txt` (Python 3.13).

## Commands
| Task | Command | Needs |
|---|---|---|
| Tests | `python -m pytest tests -q` | core (+optional for training smoke test) |
| Build synthetic intent data + splits | `python scripts/build_starter_dataset.py` | core |
| TF-IDF intent baseline | `python scripts/train_baseline.py --model tfidf` | core |
| Embedding + LR baseline | `python scripts/train_baseline.py --model embedding` | sentence-transformers + HF download |
| Zero-shot transformer inference | `python scripts/train_baseline.py --model zeroshot` | same |
| Ingest corpus + retrieval ablations | `python scripts/ingest_and_eval_rag.py [--dense] [--corpus DIR --real]` | core (`--dense`: HF download) |
| Compare the 6 systems | `python scripts/compare_systems.py` | core (reports PENDING where blocked) |
| Gemini teacher data | `python scripts/generate_teacher_data.py` | `GEMINI_API_KEY` + network |
| SFT data (document-level split) | `python scripts/build_sft_data.py --source teacher\|template` | — |
| Training dry run (hardware check) | `python -m legalai.training.train_sft --config configs/lora.yaml --dry-run` | torch |
| LoRA / QLoRA / full FT | same with `configs/{lora,qlora,full_ft}.yaml` | GPU (QLoRA/full: CUDA required; gated) |
| API | `uvicorn legalai.api.app:app_factory --factory --port 8000` (docs at `/docs`) | core |
| MLflow UI | `mlflow ui --backend-store-uri sqlite:///mlflow.db` | mlflow |

## API
`GET /health` · `POST /chat` · `POST /rag/query` · `POST /documents/upload` · `POST /documents/process` ·
`POST /nlp/detect-language` · `POST /nlp/classify-intent`. RAG and Gemini are independent switches
(`ENABLE_RAG`, `ENABLE_GEMINI`, per-request `use_rag` / `use_gemini`). Gemini failure falls back to extractive answers.
Typical flow: upload → `/documents/process` (`is_synthetic` flag!) → `/rag/query`.

## Layout
`src/legalai/` — `nlp/` (normalization, language ID, classifiers) · `data/` (extraction, article parsing, JSONL, splits) ·
`rag/` (chunking, BM25/dense/hybrid, Qdrant, pipeline) · `gemini/` (service, privacy guard, generator) ·
`training/` (hardware gate, formatter, TRL/PEFT trainer) · `evaluation/` (metrics, intent + RAG eval) · `api/`.
`configs/` training YAMLs · `data/benchmarks/templates/` per-language benchmark templates · `docs/ANNOTATION_GUIDELINES.md`.

## What works where
- **No external services:** everything except the items below (BM25 RAG, extractive answers, abstention, TF-IDF, API, tests).
- **Needs HuggingFace access (blocked in the dev sandbox):** embedding baseline, dense/hybrid retrieval with real encoders, reranker, base-LLM generation.
- **Needs Gemini credentials + network:** teacher data, LLM-judge faithfulness, Gemini answer generation.
- **Needs a GPU:** meaningful LoRA, all QLoRA (bitsandbytes), full fine-tuning. `train_sft.py` refuses infeasible requests.

## Known limitations
See `IMPLEMENTATION_STATUS.md` (no OCR for scanned PDFs; heuristic language ID; lexical retrieval is monolingual; no real legal corpus).
