# Implementation status

Last verified: 2026-12-20. Environment: CPU only (2 cores, 7.8 GB RAM), no GPU, Python 3.13.
`huggingface.co` and `generativelanguage.googleapis.com` are **blocked** from the dev sandbox, so nothing needing
model downloads or Gemini was executed.

## Tests
`python -m pytest tests -q` → **60 passed** (includes a real 2-step TRL+PEFT+MLflow LoRA run on a tiny *random* Llama:
verifies API compatibility only, says nothing about quality). API verified separately against a live uvicorn server.

## Priority status
| P | Area | Status |
|---|---|---|
| 1 | Foundation (config, schemas, logging, exceptions, deps, README) | DONE |
| 2 | Dataset engineering (PDF/DOCX/TXT extraction, cleaning, Arabic/Arabizi normalization, language ID, article extraction, group-aware splits, JSONL validation, synthetic starter set, guidelines) | DONE (no OCR; language ID is heuristic) |
| 3 | NLP baselines | TF-IDF+LR **DONE & MEASURED**. Embedding+LR, zero-shot transformer, HF generator: code written, **NOT RUN** (no weights) |
| 4 | RAG (chunking, BM25, dense, hybrid RRF/weighted, Qdrant + in-memory, reranker hook, citations, abstention, extractive generator) | DONE. BM25 path measured. Dense/hybrid/Qdrant tested with a **fake hash encoder only** (not semantic); reranker untested |
| 5 | Gemini module (JSON validation, retry, privacy guard, question gen, paraphrase, teacher data, judge, error classification) | DONE, tested with **mock transport only**; never called the real API |
| 6 | LoRA/QLoRA/full training prep | DONE; hardware-gated. Only tiny-random LoRA executed. QLoRA/full never executed |
| 7 | Evaluation (accuracy/P/R/macro-F1, Recall@K, MRR, citation precision, abstention/hallucination proxy, per-language, latency/RSS, faithfulness interface, benchmark templates, 6-system comparator) | DONE; faithfulness = interface only (null until a judge is supplied) |
| 8 | FastAPI (all 7 endpoints, validation, independent RAG/Gemini toggles, upload hardening) | DONE |
| 9 | Tests + docs | DONE |

## Measured results (ALL on SYNTHETIC data; pipeline checks, not performance claims)
- TF-IDF+LR intent, synthetic test split n=30 (5 unseen request families × 6 classes, each in 5 languages): accuracy 0.367, macro-F1 0.343 (val: 0.400 / 0.365). Weakest on Darja (acc 0.17). Low by construction: the group split puts every translation of a request in one split, so a lexical model cannot transfer across languages from 135 training rows. Not evidence about real-world difficulty.
- BM25 RAG on a fictional 2-document corpus (14 chunks), 12 synthetic queries, k=3: Recall@3 0.889, MRR 0.889, abstention recall 1.0, over-abstention 0.111, citation precision 0.421 (system cites top 3 chunks; usually 1 is gold). The one miss is an English query over a FR/AR corpus (expected for lexical retrieval). Abstention threshold was set on these same queries, so these numbers are optimistic.

## Pending (not run, with blocker)
Embedding baseline, zero-shot transformer, dense/hybrid retrieval with real encoder, base LLM, fine-tuned model, all "+RAG" generation systems, Gemini systems, faithfulness scores, LoRA vs QLoRA vs full comparison. Blockers: HF access, Gemini key, GPU. See `reports/system_comparison.md`.

## Not implemented / known gaps
- No real Algerian legal corpus (Journal Officiel etc.) and no real annotated user data; benchmark templates are empty.
- No OCR for scanned PDFs (raises a clear `ExtractionError`).
- Language ID and Darja/Arabizi handling are heuristic word lists; Arabizi→Arabic is a lossy hint, not transliteration.
- Fairness/privacy experiments (research Q8): only the PII guard exists; no fairness evaluation code.
- Domain-transfer and dialect-transfer experiments: infrastructure (per-language metrics, group splits) only.
- Privacy guard is regex-based; it cannot detect names or addresses.
- API has no authentication or rate limiting; uploads are written to `data/raw`.

## Files
Source: `src/legalai/**` (~2.3k lines). Scripts: `scripts/*.py`. Tests: `tests/*.py` (~1.1k lines incl. scripts count). Configs: `configs/{lora,qlora,full_ft}.yaml`. Docs: `README.md`, `DECISIONS.md`, `NEXT_STEPS.md`, `docs/ANNOTATION_GUIDELINES.md`, `docs/TESTED_VERSIONS.txt`. Reports: `reports/`.
