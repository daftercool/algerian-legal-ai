"""Adapter so Gemini can act as the answer generator of the RAG pipeline (optional, never required)."""
from __future__ import annotations

from typing import Sequence

from ..rag.pipeline import build_context
from ..schemas import Language, RetrievedChunk
from .service import GeminiService, assert_no_pii


class GeminiGenerator:
    name = "gemini"

    def __init__(self, service: GeminiService):
        self.service = service

    def generate(self, query: str, retrieved: Sequence[RetrievedChunk], language: Language) -> str:
        assert_no_pii(query)  # user text must never carry private data to a third party
        ctx = build_context(retrieved)
        ans = self.service.teacher_answer(query, ctx)
        return ans.answer
