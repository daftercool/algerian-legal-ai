import json

import pytest
from fastapi.testclient import TestClient

from legalai.api.app import AppState, create_app, safe_filename
from legalai.config import Settings
from legalai.data.jsonl import load_jsonl
from legalai.exceptions import GeminiError, GeminiUnavailableError, PrivacyError
from legalai.gemini.service import GeminiService, assert_no_pii, extract_json, find_pii, redact_pii
from legalai.nlp.classifiers import TfidfIntentClassifier
from legalai.rag.pipeline import RAGPipeline
from legalai.schemas import Chunk

QS = json.dumps({"questions": [{"question": "Q?", "language": "fr"}]})
ANS = json.dumps({"answer": "Quatre heures [1].", "answerable_from_context": True, "cited_article": "4"})


class Scripted:
    """Mock transport returning scripted replies in order; records prompts."""
    def __init__(self, *replies):
        self.replies, self.prompts = list(replies), []

    def __call__(self, prompt):
        self.prompts.append(prompt)
        r = self.replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


def svc(*replies, retries=3):
    t = Scripted(*replies)
    return GeminiService(t, max_retries=retries, sleep=lambda s: None), t


# ---------- JSON / retry ----------
def test_extract_json_variants():
    assert extract_json('```json\n{"a":1}\n```') == {"a": 1}
    assert extract_json('Sure! {"a": 1} hope that helps') == {"a": 1}
    with pytest.raises(json.JSONDecodeError):
        extract_json("no json here")


def test_valid_json_first_try():
    s, t = svc(QS)
    assert s.generate_questions("texte")[0 if False else "questions"] if False else s.generate_questions("texte").questions[0]["question"] == "Q?"
    assert s.calls == 1


def test_retries_on_malformed_then_schema_violation_then_success():
    s, t = svc("garbage", json.dumps({"questions": []}), QS)
    assert s.generate_questions("texte").questions
    assert s.calls == 3 and "previous reply was invalid" in t.prompts[1]


def test_retries_on_transport_errors_and_gives_up():
    s, _ = svc(RuntimeError("503"), RuntimeError("429"), RuntimeError("boom"))
    with pytest.raises(GeminiError):
        s.generate_questions("texte")
    assert s.calls == 3


def test_missing_credentials_not_retried(monkeypatch):
    monkeypatch.setattr("legalai.gemini.service.get_settings", lambda: Settings(gemini_api_key=""))
    s = GeminiService(max_retries=3, sleep=lambda s: None)
    with pytest.raises(GeminiUnavailableError):
        s.generate_questions("texte")
    assert s.calls == 1


def test_faithfulness_range_enforced():
    s, _ = svc(json.dumps({"faithfulness": 1.7}), json.dumps({"faithfulness": 0.8}))
    assert s.evaluate_answer("q", "a", "c").faithfulness == 0.8   # first reply invalid (>1) -> retried


def test_error_classification_enum():
    s, _ = svc(json.dumps({"error_type": "hallucination", "explanation": "x"}))
    assert s.classify_error("q", "a", "c").error_type.value == "hallucination"


# ---------- privacy ----------
@pytest.mark.parametrize("text", ["write to a.b@mail.com", "appelez 0551 23 45 67", "+213 661234567",
                                  "id 123456789012345678", "compte 1234567890123"])
def test_pii_detected_and_blocked_before_any_call(text):
    assert find_pii(text)
    s, t = svc(QS)
    with pytest.raises(PrivacyError):
        s.generate_questions(text)
    assert t.prompts == []          # nothing was sent


def test_clean_text_passes_and_redaction_works():
    assert find_pii("Article 12 : durée de 24 mois, 1000 unités") == []
    assert "<EMAIL>" in redact_pii("mail me at x@y.org")
    assert_no_pii("texte juridique ordinaire")


def test_teacher_dataset_builder_flags_and_skips_failures(tmp_path):
    chunks = [Chunk(chunk_id="c1", doc_id="d", text="Article 4 : quatre heures.", article_number="4", is_synthetic=True),
              Chunk(chunk_id="c2", doc_id="d", text="contact: x@y.com", article_number="5")]
    s, _ = svc(QS, ANS)
    out = tmp_path / "t.jsonl"
    assert s.build_teacher_dataset(chunks, out) == 1          # c2 skipped by privacy guard
    row = json.loads(out.read_text().splitlines()[0])
    assert row["teacher_generated"] and not row["human_reviewed"] and row["is_synthetic"] and row["source_chunk_id"] == "c1"


# ---------- API ----------
def make_state(tmp_path, corpus_dir=None, *, rag=True, gemini=False, key="", transport=None, with_model=True):
    st = AppState(settings=Settings(enable_rag=rag, enable_gemini=gemini, gemini_api_key=key),
                  raw_dir=tmp_path / "raw", processed_dir=tmp_path / "proc",
                  pipeline=RAGPipeline(abstain_threshold=0.15, chunk_max_chars=400),
                  gemini=GeminiService(transport, sleep=lambda s: None))
    if with_model:
        d = load_jsonl(__import__("pathlib").Path(__file__).resolve().parents[1] / "data/synthetic/intents_train.jsonl",
                       __import__("legalai.schemas", fromlist=["IntentExample"]).IntentExample)
        st.intent_model = TfidfIntentClassifier().fit([r.text for r in d], [r.label.value for r in d])
    if corpus_dir:
        for f in sorted(corpus_dir.glob("*.txt")):
            st.pipeline.add_file(f, is_synthetic=True)
        st.pipeline.build_index()
    return st


def client(st):
    return TestClient(create_app(st))


def test_health_and_validation(tmp_path):
    c = client(make_state(tmp_path))
    h = c.get("/health").json()
    assert h["status"] == "ok" and h["intent_model_loaded"] and not h["gemini_configured"]
    assert c.post("/nlp/detect-language", json={"text": ""}).status_code == 422
    assert c.post("/rag/query", json={"query": "x", "top_k": 99}).status_code == 422
    assert c.post("/rag/query", json={"query": "x", "method": "weird"}).status_code == 422


def test_detect_and_classify(tmp_path):
    c = client(make_state(tmp_path))
    assert c.post("/nlp/detect-language", json={"text": "How do I register a company?"}).json()["language"] == "en"
    r = c.post("/nlp/classify-intent", json={"text": "Merci beaucoup"}).json()
    assert abs(sum(r["probabilities"].values()) - 1) < 0.01 and r["intent"] in r["probabilities"]
    c2 = client(make_state(tmp_path, with_model=False))
    assert c2.post("/nlp/classify-intent", json={"text": "x"}).status_code == 503


def test_rag_query_empty_index_disabled_and_ok(tmp_path, corpus_dir):
    assert client(make_state(tmp_path)).post("/rag/query", json={"query": "durée"}).status_code == 409
    assert client(make_state(tmp_path, corpus_dir, rag=False)).post("/rag/query", json={"query": "durée"}).status_code == 503
    c = client(make_state(tmp_path, corpus_dir))
    r = c.post("/rag/query", json={"query": "Quelle est la durée maximale d'une location de vélo ?", "method": "bm25"}).json()
    assert not r["abstained"] and r["citations"][0]["article_number"] == "4" and r["generator"] == "extractive"
    r = c.post("/rag/query", json={"query": "What is the capital of France?"}).json()
    assert r["abstained"] and r["citations"] == []


def test_gemini_toggle_independent_of_rag(tmp_path, corpus_dir):
    q = {"query": "Quelle est la durée maximale d'une location de vélo ?", "method": "bm25"}
    # requested but no credentials -> 503, RAG itself still works without it
    c = client(make_state(tmp_path, corpus_dir))
    assert c.post("/rag/query", json={**q, "use_gemini": True}).status_code == 503
    assert c.post("/rag/query", json=q).status_code == 200
    # with an injected (mock) transport Gemini becomes the generator
    t = Scripted(ANS)
    c = client(make_state(tmp_path, corpus_dir, gemini=True, transport=t))
    r = c.post("/rag/query", json=q).json()
    assert r["generator"] == "gemini" and "Quatre heures" in r["answer"] and "SYNTHETIC" in r["answer"]
    # Gemini failure -> graceful extractive fallback
    c = client(make_state(tmp_path, corpus_dir, transport=Scripted(*[RuntimeError("down")] * 3)))
    r = c.post("/rag/query", json={**q, "use_gemini": True}).json()
    assert r["generator"] == "extractive" and not r["abstained"]


def test_gemini_never_receives_pii(tmp_path, corpus_dir):
    t = Scripted(ANS)
    c = client(make_state(tmp_path, corpus_dir, transport=t))
    r = c.post("/rag/query", json={"query": "durée de location, mon email est a@b.com", "method": "bm25", "use_gemini": True})
    assert r.status_code == 422 and t.prompts == []


class StubIntent:
    """Deterministic intent model so routing logic is tested independently of classifier quality."""
    name, classes_ = "stub", ["small_talk", "legal_question"]

    def __init__(self, conf):
        self.conf = conf

    def predict_proba(self, texts):
        import numpy as np
        return np.array([[self.conf, 1 - self.conf] if "merci" in t.lower() else [1 - self.conf, self.conf] for t in texts])


def test_chat_routes_by_intent_and_toggles(tmp_path, corpus_dir):
    st = make_state(tmp_path, corpus_dir, with_model=False)
    st.intent_model = StubIntent(0.9)
    c = client(st)
    r = c.post("/chat", json={"message": "Merci beaucoup pour votre aide."}).json()
    assert r["intent"] == "small_talk" and not r["rag_used"]
    r = c.post("/chat", json={"message": "Quelle est la durée maximale d'une location de vélo ?"}).json()
    assert r["rag_used"] and not r["abstained"] and r["citations"]
    r = c.post("/chat", json={"message": "Quelle est la durée maximale d'une location de vélo ?", "use_rag": False}).json()
    assert not r["rag_used"] and r["abstained"]


def test_low_confidence_intent_never_short_circuits_a_real_question(tmp_path, corpus_dir):
    st = make_state(tmp_path, corpus_dir, with_model=False)
    st.intent_model = StubIntent(0.4)      # predicts small_talk for "merci" but below the confidence gate
    r = client(st).post("/chat", json={"message": "merci, quelle est la durée maximale d'une location de vélo ?"}).json()
    assert r["rag_used"] and r["citations"]


def test_upload_process_query_flow_and_security(tmp_path):
    st = make_state(tmp_path)
    c = client(st)
    doc = "Article 1 : Les chats domestiques doivent être vaccinés chaque année.\nArticle 2 : L'amende est de trois cents unités."
    up = c.post("/documents/upload", files={"file": ("../../evil name.txt", doc.encode(), "text/plain")})
    assert up.status_code == 200 and "/" not in up.json()["filename"] and (st.raw_dir / up.json()["filename"]).exists()
    assert c.post("/documents/upload", files={"file": ("x.exe", b"MZ", "application/octet-stream")}).status_code == 415
    assert c.post("/documents/upload", files={"file": ("e.txt", b"", "text/plain")}).status_code == 400
    p = c.post("/documents/process", json={"is_synthetic": True}).json()
    assert p["n_chunks"] == 2 and not p["failed"] and (st.processed_dir / "chunks.jsonl").exists()
    bad = c.post("/documents/process", json={"filenames": ["../../etc/passwd"]}).json()
    assert bad["processed"] == [] and bad["failed"]
    r = c.post("/rag/query", json={"query": "Les chats doivent-ils être vaccinés ?", "method": "bm25"}).json()
    assert not r["abstained"] and r["citations"][0]["article_number"] == "1"


def test_safe_filename():
    assert safe_filename("../../a b.pdf") == "a b.pdf"
    assert safe_filename("") == ""
    assert safe_filename("مرسوم.pdf") == "مرسوم.pdf"
