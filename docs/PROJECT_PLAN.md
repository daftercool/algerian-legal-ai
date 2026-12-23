# Project plan: how the pieces fit

## Goal
A multilingual (Arabic, Darja, Arabizi, French, English) legal **information** assistant that answers from real
documents, cites its sources, and says "I don't know" when the documents don't support an answer.

## Architecture (data flows left to right)
```
PDF/DOCX/TXT ──> extraction ──> cleaning/normalization ──> article parsing ──> legal-aware chunks
                                                                                    │
                                   BM25 ──┐                                         ▼
user question ─> language ID ─────┤                                         index (BM25 + optional dense/Qdrant)
              └> intent class.    dense ─┴─> hybrid (RRF) ─> [reranker] ─> context ─> generator ─> answer + citations
                                                                         └─> abstain if evidence too weak
generator = extractive (default, offline)  |  local LLM (base or LoRA)  |  Gemini (optional)
```
Every chunk keeps `doc_id`, article number and character offsets, so each answer traces back to the original file.

## Roles of each model
- **TF-IDF + LogisticRegression**: cheap intent baseline every other model must beat.
- **Multilingual encoder** (sentence-transformers): embeddings for dense retrieval and an embedding-based intent baseline.
- **Small LLM + LoRA/QLoRA**: the student, fine-tuned to answer only from sources and to refuse otherwise.
- **Gemini**: the teacher. Generates questions/paraphrases and draft answers for training data, and can act as judge. Never required for RAG; never sent personal data.

## Phases and where they live
| Phase | What | Code | State |
|---|---|---|---|
| 1 | Foundation | `config.py`, `schemas.py`, `logging_utils.py` | done |
| 2 | Data engineering | `data/`, `nlp/normalize.py`, `scripts/build_starter_dataset.py` | done (synthetic data only) |
| 3 | NLP baselines | `nlp/classifiers.py`, `scripts/train_baseline.py` | TF-IDF run; others need HF access |
| 4 | RAG | `rag/` | done; BM25 measured |
| 5 | Gemini teacher | `gemini/` | done; mock-tested only |
| 6 | LoRA/QLoRA prep | `training/`, `configs/` | done; needs GPU to run for real |
| 7 | Evaluation | `evaluation/`, `scripts/compare_systems.py` | done; 3 of 6 systems measured |
| 8 | API | `api/app.py` | done |
| 9 | Tests/docs | `tests/`, `*.md` | 60 passing |

## Experiments the infrastructure supports
1. Small fine-tuned model vs TF-IDF vs large prompted-only: `compare_systems.py`.
2. LoRA vs QLoRA vs full fine-tuning: three YAML configs, same trainer, MLflow tracking.
3. Chunking and embedding impact: `ingest_and_eval_rag.py` (legal vs fixed chunking; `--dense`).
4. BM25 vs dense vs hybrid: same script, `method` switch.
5. Dialect/language transfer: per-language metrics and cross-language group splits.
6. Hallucination/abstention: `abstention_metrics`, unanswerable queries in benchmarks.
7. Domain transfer, fairness, privacy: only partial support (see IMPLEMENTATION_STATUS.md).

## Recommended order from here
1. Collect real public legal texts (`data/raw/`) and write a real benchmark per language (`data/benchmarks/templates/`).
2. Run the blocked baselines on a machine with Hugging Face access; re-tune the abstention threshold on held-out data.
3. Generate teacher data with Gemini, **human-review it**, then fine-tune on a GPU.
4. Compare all six systems; only then make performance claims.

Read next: `README.md` (commands), `IMPLEMENTATION_STATUS.md` (what is real), `NEXT_STEPS.md` (exact commands), `DECISIONS.md` (why).
