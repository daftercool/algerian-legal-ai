"""Generate teacher-student SFT rows with Gemini from processed chunks. REQUIRES GEMINI_API_KEY + network.

  python scripts/generate_teacher_data.py --chunks data/processed/chunks.jsonl --max-chunks 50

Privacy: chunks containing PII-like strings are skipped by the service. Use PUBLIC legal text or synthetic fixtures only.
Output rows are teacher_generated=True, human_reviewed=False: review before training.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from legalai.config import get_settings  # noqa: E402
from legalai.data.jsonl import load_jsonl  # noqa: E402
from legalai.exceptions import GeminiUnavailableError  # noqa: E402
from legalai.gemini.service import GeminiService  # noqa: E402
from legalai.schemas import Chunk  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", default=str(ROOT / "data/processed/chunks.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "data/synthetic/teacher_dataset.jsonl"))
    ap.add_argument("--max-chunks", type=int, default=50)
    ap.add_argument("--questions-per-chunk", type=int, default=2)
    a = ap.parse_args()
    if not get_settings().gemini_available:
        raise SystemExit("GEMINI_API_KEY is not set (copy .env.example to .env). Nothing was sent.")
    chunks = load_jsonl(Path(a.chunks), Chunk)[: a.max_chunks]
    try:
        n = GeminiService().build_teacher_dataset(chunks, Path(a.out), questions_per_chunk=a.questions_per_chunk)
    except GeminiUnavailableError as e:
        raise SystemExit(str(e))
    print(f"wrote {n} teacher rows -> {a.out}")


if __name__ == "__main__":
    main()
