import numpy as np
import pytest

from legalai.evaluation.metrics import (abstention_metrics, citation_precision, classification_report_dict, mrr,
                                        per_group_metrics, recall_at_k)
from legalai.evaluation.rag_eval import evaluate_rag, load_benchmark
from legalai.rag.chunking import chunk_document
from legalai.rag.pipeline import ABSTAIN_MESSAGES, RAGPipeline
from legalai.rag.retrievers import (BM25Retriever, DenseRetriever, HybridRetriever, InMemoryVectorStore, QdrantStore)
from legalai.schemas import Language


# ---------- metrics with hand-computed values ----------
def test_recall_and_mrr_known_values():
    ranked = [["a", "b", "c"], ["x", "y", "z"], ["p", "q", "r"]]
    rel = [{"b"}, {"z"}, {"nope"}]
    assert recall_at_k(ranked, rel, 1) == 0.0
    assert recall_at_k(ranked, rel, 2) == pytest.approx(1 / 3)
    assert recall_at_k(ranked, rel, 3) == pytest.approx(2 / 3)
    assert mrr(ranked, rel) == pytest.approx((1 / 2 + 1 / 3 + 0) / 3)
    assert mrr([["a"]], [set()]) == 0.0  # no relevant -> excluded, not a crash


def test_citation_precision():
    assert citation_precision([["a", "b"], ["c"]], [{"a"}, {"c"}]) == pytest.approx(2 / 3)
    assert citation_precision([], []) == 0.0


def test_abstention_metrics():
    m = abstention_metrics([True, True, False, False], [False, True, True, False])
    assert m["abstention_precision"] == 0.5 and m["abstention_recall"] == 0.5
    assert m["over_abstention_rate"] == 0.5 and m["unsupported_answer_rate"] == 0.5


def test_classification_and_group_metrics():
    r = classification_report_dict(["a", "a", "b", "b"], ["a", "b", "b", "b"], ["a", "b"])
    assert r["accuracy"] == 0.75 and r["per_class"]["a"]["recall"] == 0.5
    g = per_group_metrics(["a", "b"], ["a", "a"], ["fr", "en"], ["a", "b"])
    assert g["fr"]["accuracy"] == 1.0 and g["en"]["accuracy"] == 0.0 and g["fr"]["low_sample_warning"]


# ---------- RAG ----------
@pytest.fixture
def pipe(corpus_dir):
    p = RAGPipeline(abstain_threshold=0.15, chunk_max_chars=400)
    for f in sorted(corpus_dir.glob("*.txt")):
        p.add_file(f, is_synthetic=True)
    p.build_index()
    return p


def test_legal_chunking_one_chunk_per_article_with_metadata(pipe):
    arts = {c.article_number for c in pipe.chunks if c.metadata["title"] == "fixture_fr"}
    assert arts == {str(i) for i in range(1, 8)}
    c = pipe.chunks[0]
    assert c.doc_id and c.is_synthetic and c.metadata["source_path"].endswith(".txt")


def test_long_article_is_split_but_keeps_article_number():
    from legalai.schemas import DocumentMetadata, ExtractedDocument, LegalArticle
    long = ". ".join(f"Phrase numéro {i} du texte" for i in range(60)) + "."
    doc = ExtractedDocument(metadata=DocumentMetadata(doc_id="d1", title="t"), text=long,
                            articles=[LegalArticle(number="9", text=long)])
    ch = chunk_document(doc, max_chars=300)
    assert len(ch) > 3 and all(c.article_number == "9" for c in ch) and all(len(c.text) <= 450 for c in ch)


def test_bm25_finds_right_article_fr_and_ar(pipe):
    top = pipe.retrieve("Quelle est la durée maximale d'une location de vélo ?", 1, "bm25")[0].chunk
    assert (top.metadata["title"], top.article_number) == ("fixture_fr", "4")
    top = pipe.retrieve("ما هي رسوم الاشتراك السنوية؟", 1, "bm25")[0].chunk
    assert (top.metadata["title"], top.article_number) == ("fixture_ar", "3")


def test_answer_has_citations_and_synthetic_warning(pipe):
    r = pipe.answer("Que faire en cas de perte du vélo ?", method="bm25")
    assert not r.abstained and r.citations and r.citations[0].article_number == "5"
    assert "SYNTHETIC" in r.answer and r.citations[0].is_synthetic


@pytest.mark.parametrize("q,lang", [
    ("Quels sont les droits d'un salarié en cas de licenciement abusif ?", Language.FRENCH),
    ("What is the capital of France?", Language.ENGLISH),
    ("ما هي شروط تسجيل علامة تجارية؟", Language.ARABIC),
])
def test_abstains_on_unrelated_questions_in_user_language(pipe, q, lang):
    r = pipe.answer(q, method="bm25")
    assert r.abstained and not r.citations and r.answer == ABSTAIN_MESSAGES[lang]


def test_empty_index_abstains():
    p = RAGPipeline()
    p.build_index()
    assert p.answer("anything at all", method="bm25").abstained


def test_missing_encoder_falls_back_to_bm25(pipe):
    assert pipe.retrieve("durée maximale location", 1, "hybrid")[0].method == "bm25"


def test_dense_hybrid_and_qdrant_memory_with_fake_encoder(corpus_dir, fake_encoder):
    for store in (InMemoryVectorStore(), QdrantStore("t_test", 128)):
        p = RAGPipeline(encoder=fake_encoder, store=store, chunk_max_chars=400)
        for f in sorted(corpus_dir.glob("*.txt")):
            p.add_file(f, is_synthetic=True)
        p.build_index()
        assert len(store) == len(p.chunks)
        for method in ("dense", "hybrid"):
            top = p.retrieve("Quelle est la durée maximale d'une location", 3, method)
            assert any(r.chunk.article_number == "4" and r.chunk.metadata["title"] == "fixture_fr" for r in top)
    hy = HybridRetriever(p.bm25, p.dense, mode="weighted")
    assert hy.search("frais inscription annuels", 2)


def test_evaluation_on_fixture_runs_and_is_bounded(pipe, corpus_dir):
    bench = load_benchmark(corpus_dir.parents[1] / "benchmarks" / "retrieval_fixture.jsonl")
    res = evaluate_rag(pipe, bench, method="bm25", k=3)
    assert 0 <= res["recall@3"] <= 1 and 0 <= res["mrr"] <= res["recall@3"] + 1e-9
    assert res["faithfulness"] is None and "pending" in res["faithfulness_note"]
    assert res["benchmark_is_synthetic"]
    # regression guard on the (tiny, synthetic) fixture: every monolingual answerable query must hit within top-3
    assert res["by_language"]["fr"]["hit@k_answerable"] == 1.0 and res["by_language"]["ar"]["hit@k_answerable"] == 1.0
