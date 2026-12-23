"""FastAPI application factory. RAG and Gemini are independently switchable (settings + per-request override)."""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse

from ..config import Settings, get_settings
from ..exceptions import ExtractionError, GeminiError, LegalAIError, ModelNotTrainedError, PrivacyError
from ..gemini.generator import GeminiGenerator
from ..gemini.service import GeminiService
from ..logging_utils import get_logger
from ..nlp.classifiers import TfidfIntentClassifier
from ..nlp.normalize import detect_language
from ..rag.pipeline import ABSTAIN_MESSAGES, RAGPipeline
from ..schemas import (ChatRequest, ChatResponse, ClassifyIntentRequest, ClassifyIntentResponse,
                       DetectLanguageRequest, DetectLanguageResponse, HealthResponse, Intent, Language,
                       ProcessDocumentsRequest, ProcessDocumentsResponse, RAGQueryRequest, RAGQueryResponse,
                       UploadResponse)

log = get_logger(__name__)
ALLOWED_EXT = {".pdf", ".docx", ".txt", ".md"}
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
INTENT_SHORTCUT_CONFIDENCE = 0.5

SMALL_TALK_REPLY = {
    Language.ARABIC: "مرحبا! يمكنني مساعدتك في أسئلة المعلومات القانونية. ما سؤالك؟",
    Language.DARJA: "أهلا! نقدر نعاونك في المعلومات القانونية. واش حبيت تسول؟",
    Language.ARABIZI: "Ahla! nqder n3awnek fel ma3loumat el qanouniya. wach 7bit tsewel?",
    Language.FRENCH: "Bonjour ! Je peux vous aider avec des informations juridiques. Quelle est votre question ?",
    Language.ENGLISH: "Hello! I can help with legal information questions. What would you like to know?",
}
OUT_OF_SCOPE_REPLY = {
    Language.FRENCH: "Je suis limité aux questions juridiques et administratives.",
    Language.ENGLISH: "I can only help with legal and administrative questions.",
}


@dataclass
class AppState:
    settings: Settings
    raw_dir: Path
    processed_dir: Path
    intent_model: Optional[TfidfIntentClassifier] = None
    pipeline: RAGPipeline = field(default_factory=RAGPipeline)
    gemini: GeminiService = field(default_factory=GeminiService)


def default_state() -> AppState:
    s = get_settings()
    st = AppState(settings=s, raw_dir=s.data_path / "raw", processed_dir=s.data_path / "processed",
                  pipeline=RAGPipeline(abstain_threshold=s.abstain_threshold))
    try:
        st.intent_model = TfidfIntentClassifier.load(s.models_path / "intent_tfidf.joblib")
    except ModelNotTrainedError:
        log.warning("Intent model not found; /nlp/classify-intent returns 503 until trained")
    chunks = st.processed_dir / "chunks.jsonl"
    if chunks.exists():
        st.pipeline.load_chunks(chunks)
    return st


def safe_filename(name: str) -> str:
    name = Path(name or "").name                       # drop any directory components
    name = re.sub(r"[^\w.\- \u0600-\u06FF]", "_", name).strip(" .")
    return name[:120]


def create_app(state: AppState | None = None) -> FastAPI:
    app = FastAPI(title="Algerian Legal AI", version="0.1.0",
                  description="Research prototype. Legal INFORMATION only, not legal advice.")
    st = state or default_state()
    app.state.st = st

    @app.get("/", include_in_schema=False)
    def interface():
        return FileResponse(Path(__file__).with_name("static") / "index.html")

    def rag_on(req: Optional[bool]) -> bool:
        return st.settings.enable_rag if req is None else req

    def gemini_on(req: Optional[bool]) -> bool:
        return (st.settings.enable_gemini if req is None else req)

    def run_rag(query: str, k: int, method: str, use_gemini: Optional[bool]) -> RAGQueryResponse:
        generator = None
        want_gemini = gemini_on(use_gemini)
        if want_gemini:
            if not (st.settings.gemini_available or st.gemini._fn):  # no credentials and no injected transport
                raise HTTPException(503, "Gemini requested but GEMINI_API_KEY is not configured")
            generator = GeminiGenerator(st.gemini)
        try:
            return st.pipeline.answer(query, k=k, method=method, generator=generator)
        except PrivacyError as e:
            raise HTTPException(422, str(e))
        except GeminiError as e:
            log.error("Gemini failed, falling back to extractive: %s", e)
            return st.pipeline.answer(query, k=k, method=method)

    @app.get("/health", response_model=HealthResponse)
    def health():
        s = st.settings
        return HealthResponse(status="ok", rag_enabled=s.enable_rag, gemini_enabled=s.enable_gemini,
                              gemini_configured=s.gemini_available, index_chunks=len(st.pipeline.chunks),
                              intent_model_loaded=st.intent_model is not None)

    @app.post("/nlp/detect-language", response_model=DetectLanguageResponse)
    def detect(req: DetectLanguageRequest):
        lang, scores = detect_language(req.text)
        return DetectLanguageResponse(language=lang, scores=scores)

    @app.post("/nlp/classify-intent", response_model=ClassifyIntentResponse)
    def classify(req: ClassifyIntentRequest):
        if st.intent_model is None:
            raise HTTPException(503, "Intent model not trained. Run: python scripts/train_baseline.py --model tfidf")
        P = st.intent_model.predict_proba([req.text])[0]
        probs = {c: round(float(p), 4) for c, p in zip(st.intent_model.classes_, P)}
        best = max(probs, key=probs.get)
        return ClassifyIntentResponse(intent=Intent(best), confidence=probs[best], probabilities=probs,
                                      language=detect_language(req.text)[0], model=st.intent_model.name)

    @app.post("/rag/query", response_model=RAGQueryResponse)
    def rag_query(req: RAGQueryRequest):
        if not st.settings.enable_rag:
            raise HTTPException(503, "RAG is disabled (ENABLE_RAG=false)")
        if not st.pipeline.chunks:
            raise HTTPException(409, "Index is empty. Upload and process documents first.")
        return run_rag(req.query, req.top_k, req.method, req.use_gemini)

    @app.post("/chat", response_model=ChatResponse)
    def chat(req: ChatRequest):
        lang, _ = detect_language(req.message)
        intent, shortcut_ok = None, False
        if st.intent_model is not None:
            P = st.intent_model.predict_proba([req.message])[0]
            intent = Intent(st.intent_model.classes_[int(P.argmax())])
            # Wrongly refusing a real legal question is worse than an unnecessary RAG attempt (RAG abstains on its
            # own), so small-talk/out-of-scope shortcuts require a confident classifier.
            shortcut_ok = float(P.max()) >= INTENT_SHORTCUT_CONFIDENCE
        use_rag, use_gem = rag_on(req.use_rag), gemini_on(req.use_gemini)
        if shortcut_ok and intent == Intent.SMALL_TALK:
            return ChatResponse(reply=SMALL_TALK_REPLY.get(lang, SMALL_TALK_REPLY[Language.ENGLISH]), intent=intent,
                                language=lang, rag_used=False, gemini_used=False)
        if shortcut_ok and intent == Intent.OUT_OF_SCOPE:
            return ChatResponse(reply=OUT_OF_SCOPE_REPLY.get(lang, OUT_OF_SCOPE_REPLY[Language.ENGLISH]), intent=intent,
                                language=lang, rag_used=False, gemini_used=False)
        if not use_rag:
            return ChatResponse(reply="RAG is disabled, so I have no document sources to answer from.", intent=intent,
                                language=lang, rag_used=False, gemini_used=False, abstained=True)
        if not st.pipeline.chunks:
            return ChatResponse(reply=ABSTAIN_MESSAGES.get(lang, ABSTAIN_MESSAGES[Language.UNKNOWN]), intent=intent,
                                language=lang, rag_used=True, gemini_used=False, abstained=True)
        r = run_rag(req.message, req.top_k, "hybrid", use_gem)
        return ChatResponse(reply=r.answer, intent=intent, language=lang, rag_used=True,
                            gemini_used=r.generator == "gemini", abstained=r.abstained, citations=r.citations)

    @app.post("/documents/upload", response_model=UploadResponse)
    async def upload(file: UploadFile = File(...)):
        name = safe_filename(file.filename or "")
        if not name or Path(name).suffix.lower() not in ALLOWED_EXT:
            raise HTTPException(415, f"Unsupported or missing file name; allowed: {sorted(ALLOWED_EXT)}")
        data = await file.read(MAX_UPLOAD_BYTES + 1)
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, "File too large (max 20 MB)")
        if not data:
            raise HTTPException(400, "Empty file")
        st.raw_dir.mkdir(parents=True, exist_ok=True)
        dest = st.raw_dir / name
        dest.write_bytes(data)
        return UploadResponse(filename=name, stored_path=str(dest), sha256=hashlib.sha256(data).hexdigest(),
                              size_bytes=len(data))

    @app.post("/documents/process", response_model=ProcessDocumentsResponse)
    def process(req: ProcessDocumentsRequest):
        raw = st.raw_dir.resolve()
        names = req.filenames or sorted(p.name for p in raw.glob("*") if p.suffix.lower() in ALLOWED_EXT) if raw.exists() else []
        done, failed, n_chunks = [], {}, 0
        for n in names:
            p = (raw / safe_filename(n)).resolve()
            if raw not in p.parents or not p.exists():
                failed[n] = "not found in raw directory"
                continue
            try:
                n_chunks += st.pipeline.add_file(p, is_synthetic=req.is_synthetic)
                done.append(p.name)
            except (ExtractionError, LegalAIError) as e:
                failed[n] = str(e)
        if done:
            st.pipeline.build_index()
            st.processed_dir.mkdir(parents=True, exist_ok=True)
            st.pipeline.save_chunks(st.processed_dir / "chunks.jsonl")
        return ProcessDocumentsResponse(processed=done, failed=failed, n_chunks=n_chunks)

    return app


def app_factory() -> FastAPI:  # uvicorn --factory legalai.api.app:app_factory
    return create_app()
