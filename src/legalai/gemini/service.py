"""Gemini teacher service: structured JSON generation with validation/retry, privacy guard, teacher-student data.

The transport is injectable (`generate_fn(prompt)->str`) so everything is testable offline. The real transport
uses the google-genai SDK and GEMINI_API_KEY. Nothing here is required by the RAG pipeline.
"""
from __future__ import annotations

import json
import re
import time
from enum import Enum
from pathlib import Path
from typing import Callable, Iterable, Optional, Type, TypeVar

from pydantic import BaseModel, Field, ValidationError

from ..config import get_settings
from ..data.jsonl import write_jsonl
from ..exceptions import GeminiError, GeminiUnavailableError, PrivacyError
from ..logging_utils import get_logger
from ..schemas import Chunk

log = get_logger(__name__)
T = TypeVar("T", bound=BaseModel)

# ---------------- privacy guard ----------------
_PII_PATTERNS = {
    "email": re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"),
    "dz_phone": re.compile(r"(?:\+?213|0)\s?[567](?:[\s.-]?\d{2}){4}"),
    "national_id": re.compile(r"\b\d{18}\b"),
    "long_number": re.compile(r"\b\d{9,}\b"),
    "iban_like": re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{10,30}\b"),
}


def find_pii(text: str) -> list[str]:
    return [k for k, p in _PII_PATTERNS.items() if p.search(text)]


def redact_pii(text: str) -> str:
    for k, p in _PII_PATTERNS.items():
        text = p.sub(f"<{k.upper()}>", text)
    return text


def assert_no_pii(*texts: str) -> None:
    """Raise PrivacyError if any text looks like it contains private data. Called before EVERY Gemini request."""
    for t in texts:
        found = find_pii(t)
        if found:
            raise PrivacyError(f"Refusing to send text to Gemini: possible private data ({', '.join(found)}). "
                               "Redact it first (redact_pii) or use synthetic/public text only.")


# ---------------- JSON helpers ----------------
def extract_json(raw: str):
    raw = raw.strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", raw, re.DOTALL)
    if m:
        raw = m.group(1).strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        # last resort: first {...} or [...] block
        for open_c, close_c in (("{", "}"), ("[", "]")):
            s, e = raw.find(open_c), raw.rfind(close_c)
            if s != -1 and e > s:
                try:
                    return json.loads(raw[s:e + 1])
                except json.JSONDecodeError:
                    continue
        raise


# ---------------- structured output schemas ----------------
class GeneratedQuestions(BaseModel):
    questions: list[dict] = Field(min_length=1)  # {"question": str, "language": str}


class Paraphrases(BaseModel):
    paraphrases: list[dict] = Field(min_length=1)  # {"text": str, "language": str}


class TeacherAnswer(BaseModel):
    answer: str = Field(min_length=1)
    answerable_from_context: bool
    cited_article: Optional[str] = None


class FaithfulnessVerdict(BaseModel):
    faithfulness: float = Field(ge=0.0, le=1.0)
    unsupported_claims: list[str] = Field(default_factory=list)
    rationale: str = ""


class ErrorType(str, Enum):
    HALLUCINATION = "hallucination"
    WRONG_RETRIEVAL = "wrong_retrieval"
    INCOMPLETE = "incomplete"
    WRONG_LANGUAGE = "wrong_language"
    SHOULD_HAVE_ABSTAINED = "should_have_abstained"
    OVER_ABSTENTION = "over_abstention"
    OTHER = "other"


class ErrorClassification(BaseModel):
    error_type: ErrorType
    explanation: str = ""


class GeminiService:
    def __init__(self, generate_fn: Callable[[str], str] | None = None, *, max_retries: int = 3,
                 backoff_s: float = 1.0, sleep: Callable[[float], None] = time.sleep):
        self._fn = generate_fn
        self.max_retries, self.backoff_s, self._sleep = max_retries, backoff_s, sleep
        self.calls = 0

    # ---- transport ----
    def _real_transport(self, prompt: str) -> str:
        s = get_settings()
        if not s.gemini_api_key:
            raise GeminiUnavailableError("GEMINI_API_KEY is not set")
        try:
            from google import genai
            from google.genai import types
        except ImportError as e:  # pragma: no cover
            raise GeminiUnavailableError("pip install google-genai") from e
        client = genai.Client(api_key=s.gemini_api_key)
        resp = client.models.generate_content(
            model=s.gemini_model, contents=prompt,
            config=types.GenerateContentConfig(response_mime_type="application/json", temperature=0.4))
        return resp.text or ""

    def _call(self, prompt: str) -> str:
        self.calls += 1
        return (self._fn or self._real_transport)(prompt)

    # ---- core: validated JSON with retries ----
    def generate_json(self, prompt: str, schema: Type[T]) -> T:
        assert_no_pii(prompt)
        full = (f"{prompt}\n\nReturn ONLY valid JSON matching this JSON schema, no prose:\n"
                f"{json.dumps(schema.model_json_schema())}")
        last_err = ""
        for attempt in range(1, self.max_retries + 1):
            p = full if not last_err else f"{full}\n\nYour previous reply was invalid ({last_err}). Fix it."
            try:
                raw = self._call(p)
                return schema.model_validate(extract_json(raw))
            except GeminiUnavailableError:
                raise
            except (json.JSONDecodeError, ValidationError) as e:
                last_err = str(e).splitlines()[0][:200]
                log.warning("Gemini JSON invalid (attempt %d/%d): %s", attempt, self.max_retries, last_err)
            except Exception as e:  # network / quota / SDK errors -> retry with backoff
                last_err = f"{type(e).__name__}: {str(e)[:150]}"
                log.warning("Gemini call failed (attempt %d/%d): %s", attempt, self.max_retries, last_err)
            if attempt < self.max_retries:
                self._sleep(self.backoff_s * 2 ** (attempt - 1))
        raise GeminiError(f"Gemini failed after {self.max_retries} attempts: {last_err}")

    # ---- tasks ----
    def generate_questions(self, source_text: str, n: int = 3,
                           languages: Iterable[str] = ("ar", "darja", "arabizi", "fr", "en")) -> GeneratedQuestions:
        langs = ", ".join(languages)
        return self.generate_json(
            f"From the legal text below, write {n} distinct questions a citizen might ask that the text answers. "
            f"Provide each question in each of these language varieties: {langs} (darja = Algerian dialect in Arabic "
            f"script, arabizi = Algerian dialect in Latin letters with digits). Each item: "
            f'{{"question": ..., "language": ...}}.\n\nTEXT:\n{source_text}', GeneratedQuestions)

    def paraphrase(self, text: str, languages: Iterable[str] = ("ar", "darja", "arabizi", "fr", "en")) -> Paraphrases:
        return self.generate_json(
            f"Paraphrase/translate the user message into each language variety: {', '.join(languages)}. "
            f'Preserve meaning exactly. Items: {{"text": ..., "language": ...}}.\n\nMESSAGE:\n{text}', Paraphrases)

    def teacher_answer(self, question: str, context: str) -> TeacherAnswer:
        return self.generate_json(
            "Answer the question ONLY from the context. If the context does not contain the answer set "
            "answerable_from_context=false and answer with a short refusal. Answer in the question's language.\n\n"
            f"CONTEXT:\n{context}\n\nQUESTION:\n{question}", TeacherAnswer)

    def evaluate_answer(self, question: str, answer: str, context: str) -> FaithfulnessVerdict:
        return self.generate_json(
            "Judge whether every claim in ANSWER is supported by CONTEXT. faithfulness in [0,1] "
            "(1 = fully supported). List unsupported claims.\n\n"
            f"CONTEXT:\n{context}\n\nQUESTION:\n{question}\n\nANSWER:\n{answer}", FaithfulnessVerdict)

    def classify_error(self, question: str, answer: str, context: str, gold: str = "") -> ErrorClassification:
        return self.generate_json(
            "Classify the main error in ANSWER. error_type one of: "
            f"{[e.value for e in ErrorType]}.\n\nCONTEXT:\n{context}\n\nQUESTION:\n{question}\n\n"
            f"ANSWER:\n{answer}\n\nGOLD (may be empty):\n{gold}", ErrorClassification)

    def faithfulness_fn(self) -> Callable[[str, str, list[str]], float]:
        """Adapter for evaluation.rag_eval.evaluate_rag(faithfulness_fn=...)."""
        return lambda q, a, ctx: self.evaluate_answer(q, a, "\n\n".join(ctx)).faithfulness

    # ---- teacher-student dataset ----
    def build_teacher_dataset(self, chunks: Iterable[Chunk], out_path: Path, *, questions_per_chunk: int = 2,
                              languages: Iterable[str] = ("ar", "fr", "en")) -> int:
        """For each chunk: generate questions, get grounded teacher answers, write SFT rows.

        Rows are flagged teacher_generated=True and inherit is_synthetic from the source chunk. A human review pass
        is REQUIRED before using them for training (teacher output can be wrong)."""
        rows, langs = [], list(languages)
        for c in chunks:
            try:
                qs = self.generate_questions(c.text, questions_per_chunk, langs)
            except (GeminiError, PrivacyError) as e:
                log.warning("skip chunk %s: %s", c.chunk_id, e)
                continue
            for q in qs.questions:
                try:
                    ans = self.teacher_answer(q["question"], c.text)
                except GeminiError as e:
                    log.warning("skip question: %s", e)
                    continue
                rows.append({
                    "instruction": q["question"], "language": q.get("language", "unknown"),
                    "context": c.text, "response": ans.answer, "answerable": ans.answerable_from_context,
                    "source_chunk_id": c.chunk_id, "source_doc_id": c.doc_id, "article": ans.cited_article or c.article_number,
                    "teacher_generated": True, "human_reviewed": False, "is_synthetic": c.is_synthetic,
                })
        return write_jsonl(out_path, rows)
