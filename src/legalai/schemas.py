"""Pydantic schemas shared across the pipeline and API."""
from __future__ import annotations

from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field


class Language(str, Enum):
    ARABIC = "ar"          # Modern Standard Arabic (Arabic script)
    DARJA = "darja"        # Algerian dialect in Arabic script
    ARABIZI = "arabizi"    # Arabic/Darja in Latin script + digits
    FRENCH = "fr"
    ENGLISH = "en"
    UNKNOWN = "unknown"


class Intent(str, Enum):
    LEGAL_QUESTION = "legal_question"
    DOCUMENT_REQUEST = "document_request"
    PROCEDURE_INFO = "procedure_info"
    COMPLAINT = "complaint"
    SMALL_TALK = "small_talk"
    OUT_OF_SCOPE = "out_of_scope"


class DocumentMetadata(BaseModel):
    doc_id: str
    title: str = ""
    source_path: str = ""
    doc_type: str = "unknown"          # law, decree, order, circular, court_decision, other
    language: Language = Language.UNKNOWN
    jurisdiction: str = "DZ"
    publication_date: Optional[str] = None
    journal_ref: Optional[str] = None  # e.g. Journal Officiel reference, if known
    is_synthetic: bool = False
    sha256: str = ""
    n_pages: Optional[int] = None


class LegalArticle(BaseModel):
    number: str
    heading: str = ""
    text: str


class ExtractedDocument(BaseModel):
    metadata: DocumentMetadata
    text: str
    articles: list[LegalArticle] = Field(default_factory=list)


class Chunk(BaseModel):
    chunk_id: str
    doc_id: str
    text: str
    article_number: Optional[str] = None
    heading: Optional[str] = None
    chunk_index: int = 0
    char_start: int = 0
    char_end: int = 0
    is_synthetic: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)


class Citation(BaseModel):
    chunk_id: str
    doc_id: str
    title: str = ""
    article_number: Optional[str] = None
    score: float = 0.0
    snippet: str = ""
    is_synthetic: bool = False


class RetrievedChunk(BaseModel):
    chunk: Chunk
    score: float
    method: str = "hybrid"


class IntentExample(BaseModel):
    id: str
    text: str
    label: Intent
    language: Language
    synthetic: bool = True
    doc_group: Optional[str] = None   # used for group-aware splitting
    notes: str = ""


# ---------------- API ----------------
class DetectLanguageRequest(BaseModel):
    text: str = Field(min_length=1, max_length=10000)


class DetectLanguageResponse(BaseModel):
    language: Language
    scores: dict[str, float]


class ClassifyIntentRequest(BaseModel):
    text: str = Field(min_length=1, max_length=10000)


class ClassifyIntentResponse(BaseModel):
    intent: Intent
    confidence: float
    probabilities: dict[str, float]
    language: Language
    model: str


class RAGQueryRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4000)
    top_k: int = Field(default=5, ge=1, le=20)
    method: str = Field(default="hybrid", pattern="^(bm25|dense|hybrid)$")
    use_gemini: Optional[bool] = None


class RAGQueryResponse(BaseModel):
    answer: str
    abstained: bool
    confidence: float
    citations: list[Citation]
    method: str
    generator: str
    language: Language
    latency_ms: float


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    use_rag: Optional[bool] = None
    use_gemini: Optional[bool] = None
    top_k: int = Field(default=5, ge=1, le=20)


class ChatResponse(BaseModel):
    reply: str
    intent: Optional[Intent] = None
    language: Language
    rag_used: bool
    gemini_used: bool
    abstained: bool = False
    citations: list[Citation] = Field(default_factory=list)


class UploadResponse(BaseModel):
    filename: str
    stored_path: str
    sha256: str
    size_bytes: int


class ProcessDocumentsRequest(BaseModel):
    filenames: Optional[list[str]] = None   # None = process everything in data/raw
    is_synthetic: bool = False


class ProcessDocumentsResponse(BaseModel):
    processed: list[str]
    failed: dict[str, str]
    n_chunks: int


class HealthResponse(BaseModel):
    status: str
    rag_enabled: bool
    gemini_enabled: bool
    gemini_configured: bool
    index_chunks: int
    intent_model_loaded: bool
