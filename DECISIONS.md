# Technical decisions

1. **src layout + pydantic-settings**: single `Settings` object from env/.env; every credential optional so nothing crashes without keys.
2. **Core vs optional deps**: core (sklearn, rank-bm25, PyMuPDF, FastAPI) runs on CPU with no downloads; torch/transformers/PEFT/TRL/Qdrant/Gemini are optional and imported lazily.
3. **Group-aware, label-stratified splitting**: all translations/paraphrases of one request share a `doc_group` and stay in one split. A plain random split would leak content across languages and inflate scores. Consequence: the test set contains *unseen* requests in *all* languages, so a lexical model cannot transfer across languages — this is why the TF-IDF baseline scores low (by design, honest).
4. **BM25 + extractive generator is the default RAG path**: works offline; LLM/Gemini generators are pluggable (`generate(query, retrieved, language)`). Gemini is never required.
5. **Abstention = IDF-weighted query-term coverage of the best top-3 chunk, threshold 0.15, ≥2 matched terms.** Cheap, deterministic and language-agnostic. A calibrated dense-score/cross-encoder gate is the upgrade path. Threshold chosen on 12 synthetic queries → *not tuned for real data*.
6. **BM25 retrieval keeps any chunk sharing a query term** (rank_bm25 IDF goes ≤0 on tiny corpora, so `score>0` silently dropped true matches — found by a failing test).
7. **Legal-aware chunking**: one chunk per article (long ones split on sentences, article number kept on every piece); gold labels are `(title, article)` resolved to character spans, so retrieval metrics are comparable across chunking strategies.
8. **Privacy guard before every Gemini call** (email, DZ phone, 18-digit national ID, long numbers, IBAN-like) → `PrivacyError`, nothing is sent. Regex-based: it reduces risk, it does not guarantee anonymity.
9. **Chat shortcuts need confidence ≥ 0.5**: small-talk/out-of-scope replies are only returned when the intent classifier is confident; otherwise the question goes to RAG (which abstains on its own). Refusing a real legal question is worse than a wasted retrieval.
10. **MLflow with SQLite backend**: MLflow 3.x rejects the file store.
11. **Training is hardware-gated** (`check_feasible`): QLoRA/full FT raise `HardwareError` without adequate CUDA; CPU LoRA requires `--allow-cpu` and ≤1B params. The test suite trains a tiny random Llama for 2 steps to verify the TRL/PEFT/MLflow API path only.
12. **Template SFT rows** exist solely to exercise training code (flagged `template_generated`). They are not training data for a real model.
