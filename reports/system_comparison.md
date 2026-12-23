# System comparison

All numbers use SYNTHETIC data and tiny sample sizes: pipeline checks, not performance claims.

- **1. TF-IDF baseline (intent)** — MEASURED (synthetic starter test split (n=30)): accuracy=0.367, macro_f1=0.343
- **2. Base pretrained model** — PENDING: model weights not in local cache (huggingface.co unreachable from this environment)
- **3. Fine-tuned model** — PENDING: no trained adapter found at models/lora_run1/final; run `python -m legalai.training.train_sft --config configs/lora.yaml` on a GPU after building data/processed/sft_*.jsonl
- **RAG retrieval only (BM25 + extractive answers, no LLM)** — MEASURED (synthetic fixture corpus + 12 synthetic queries (NOT real legislation)): recall@3=0.889, mrr=0.889, citation_precision=0.421
- **4. Base model + RAG** — PENDING: needs base model weights (see 2); retrieval half is measured above
- **5. Fine-tuned model + RAG** — PENDING: needs fine-tuned adapter (see 3)
- **6. Fine-tuned model + RAG + Gemini** — PENDING: needs fine-tuned adapter (see 3) AND GEMINI_API_KEY AND network access to generativelanguage.googleapis.com
- **Dense / hybrid retrieval** — PENDING: needs multilingual encoder weights; run scripts/ingest_and_eval_rag.py --dense
