import json

import fitz
import pytest
from docx import Document

from legalai.data.extraction import extract_articles, process_file
from legalai.data.jsonl import group_split, load_jsonl, split_documents, validate_intent_dataset, write_jsonl
from legalai.exceptions import DatasetValidationError, ExtractionError, ModelNotTrainedError
from legalai.nlp.classifiers import TfidfIntentClassifier
from legalai.nlp.normalize import (arabizi_to_arabic_hint, clean_text, detect_language, normalize_arabic,
                                   normalize_arabizi)
from legalai.schemas import Intent, IntentExample, Language


# ---------- normalization / language ----------
def test_arabic_normalization():
    assert normalize_arabic("الْمَادَّةُ ١٢ أحكام") == "الماده 12 احكام"
    assert normalize_arabic("إلى آخره") == "الي اخره"


def test_clean_text_collapses_whitespace_and_control_chars():
    assert clean_text("a \t b\x00\n\n\n c") == "a b\n\nc"


def test_arabizi_utils():
    assert normalize_arabizi("Waaaaach   RANI") == "waach rani"
    assert arabizi_to_arabic_hint("9anoun") == "قanoun"
    assert arabizi_to_arabic_hint("article 12") == "article 12"  # plain numbers untouched


@pytest.mark.parametrize("text,expected", [
    ("ما هي شروط تسجيل شركة؟", Language.ARABIC),
    ("واش لازم نديرو باش نخرج جواز السفر", Language.DARJA),
    ("wach lazem ndir bach nkhrej passeport", Language.ARABIZI),
    ("Comment obtenir un extrait de casier judiciaire ?", Language.FRENCH),
    ("How do I register a company?", Language.ENGLISH),
])
def test_language_detection(text, expected):
    assert detect_language(text)[0] == expected


def test_language_detection_empty_and_symbols():
    assert detect_language("")[0] == Language.UNKNOWN
    assert detect_language("12345 !!!")[0] == Language.UNKNOWN


# ---------- extraction ----------
def test_article_extraction_fr_ar_and_ordinals():
    arts = extract_articles("Article 1 : un\nsuite\nArticle 2 bis. deux\nالمادة 3: ثلاثة\nالمادة الرابعة: اربعة")
    assert [a.number for a in arts] == ["1", "2 bis", "3", "4"]
    assert "suite" in arts[0].text


def test_process_txt_pdf_docx(tmp_path):
    body = "Article 1 : Premier texte.\nArticle 2 : Second texte."
    t = tmp_path / "a.txt"; t.write_text(body, encoding="utf-8")  # noqa: E702
    d = tmp_path / "b.docx"
    doc = Document(); [doc.add_paragraph(l) for l in body.split("\n")]; doc.save(d)  # noqa: E702
    p = tmp_path / "c.pdf"
    pdf = fitz.open(); page = pdf.new_page(); page.insert_text((72, 72), "Article 1 : Premier texte."); pdf.save(p)  # noqa: E702
    for f, n_art in ((t, 2), (d, 2), (p, 1)):
        ed = process_file(f, is_synthetic=True)
        assert len(ed.articles) == n_art and ed.metadata.is_synthetic and len(ed.metadata.sha256) == 64
    assert process_file(p).metadata.n_pages == 1


def test_extraction_errors(tmp_path):
    with pytest.raises(ExtractionError):
        process_file(tmp_path / "missing.pdf")
    e = tmp_path / "empty.txt"; e.write_text("  \n ")  # noqa: E702
    with pytest.raises(ExtractionError):
        process_file(e)
    bad = tmp_path / "x.exe"; bad.write_text("hi")  # noqa: E702
    with pytest.raises(ExtractionError):
        process_file(bad)
    corrupt = tmp_path / "bad.pdf"; corrupt.write_bytes(b"not a pdf")  # noqa: E702
    with pytest.raises(ExtractionError):
        process_file(corrupt)


# ---------- jsonl / splits ----------
def _rows(n_fam=12):
    rows = []
    for i in range(n_fam):
        for lang in (Language.FRENCH, Language.ENGLISH):
            rows.append(IntentExample(id=f"{i}-{lang.value}", text=f"t{i}{lang.value}",
                                      label=Intent.LEGAL_QUESTION if i % 2 else Intent.COMPLAINT,
                                      language=lang, doc_group=f"g{i}"))
    return rows


def test_group_split_no_leakage_and_all_classes_present():
    tr, va, te = group_split(_rows(), val=0.2, test=0.2, seed=1)
    g = lambda rs: {r.doc_group for r in rs}  # noqa: E731
    assert not (g(tr) & g(va)) and not (g(tr) & g(te)) and not (g(va) & g(te))
    assert len(tr) + len(va) + len(te) == 24
    for part in (tr, va, te):
        assert {r.label for r in part} == {Intent.LEGAL_QUESTION, Intent.COMPLAINT}


def test_split_is_deterministic():
    a = group_split(_rows(), seed=7)
    b = group_split(_rows(), seed=7)
    assert [r.id for r in a[2]] == [r.id for r in b[2]]
    assert split_documents(["a", "b", "c", "d"], seed=3) == split_documents(["d", "c", "b", "a"], seed=3)


def test_jsonl_roundtrip_and_validation(tmp_path):
    p = tmp_path / "d.jsonl"
    write_jsonl(p, _rows(3))
    assert len(load_jsonl(p, IntentExample)) == 6
    p.write_text('{"id":"1","text":"x","label":"nope","language":"fr"}\nnot json\n', encoding="utf-8")
    with pytest.raises(DatasetValidationError) as ei:
        load_jsonl(p, IntentExample)
    assert "2 invalid lines" in str(ei.value)


def test_validate_dataset_rejects_duplicate_ids():
    r = _rows(2)
    r.append(r[0])
    with pytest.raises(DatasetValidationError):
        validate_intent_dataset(r)


def test_starter_dataset_is_flagged_synthetic():
    from pathlib import Path
    p = Path(__file__).resolve().parents[1] / "data/synthetic/intents_starter.jsonl"
    rows = load_jsonl(p, IntentExample)
    assert rows and all(r.synthetic for r in rows)
    assert validate_intent_dataset(rows)["n_synthetic"] == len(rows)


# ---------- classifier ----------
def test_tfidf_fit_predict_save_load(tmp_path):
    texts = ["bonjour merci", "merci beaucoup", "contrat de bail loi", "loi sur le contrat"] * 3
    labels = ["small_talk", "small_talk", "legal_question", "legal_question"] * 3
    m = TfidfIntentClassifier().fit(texts, labels)
    P = m.predict_proba(["merci bonjour"])
    assert abs(P.sum() - 1) < 1e-6
    assert m.predict(["merci bonjour"]) == ["small_talk"]
    m.save(tmp_path / "m.joblib")
    assert TfidfIntentClassifier.load(tmp_path / "m.joblib").predict(["loi contrat"]) == ["legal_question"]


def test_unfitted_and_missing_model_raise(tmp_path):
    with pytest.raises(ModelNotTrainedError):
        TfidfIntentClassifier().predict_proba(["x"])
    with pytest.raises(ModelNotTrainedError):
        TfidfIntentClassifier.load(tmp_path / "nope.joblib")
