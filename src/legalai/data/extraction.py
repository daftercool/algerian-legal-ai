"""PDF/DOCX/TXT extraction and legal-article parsing. Original file stays traceable via sha256 + path."""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

from ..exceptions import ExtractionError
from ..nlp.normalize import clean_text, detect_language, normalize_arabic
from ..schemas import DocumentMetadata, ExtractedDocument, Language, LegalArticle


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def extract_pdf(path: Path) -> tuple[str, int]:
    try:
        import fitz  # PyMuPDF
    except ImportError as e:  # pragma: no cover
        raise ExtractionError("PyMuPDF not installed") from e
    try:
        with fitz.open(path) as doc:
            pages = [p.get_text("text") for p in doc]
            return "\n\n".join(pages), len(pages)
    except Exception as e:
        raise ExtractionError(f"PDF extraction failed for {path}: {e}") from e


def extract_docx(path: Path) -> tuple[str, int | None]:
    try:
        import docx
    except ImportError as e:  # pragma: no cover
        raise ExtractionError("python-docx not installed") from e
    try:
        d = docx.Document(str(path))
        parts = [p.text for p in d.paragraphs]
        for t in d.tables:
            for row in t.rows:
                parts.append(" | ".join(c.text for c in row.cells))
        return "\n".join(parts), None
    except Exception as e:
        raise ExtractionError(f"DOCX extraction failed for {path}: {e}") from e


def extract_text(path: Path) -> tuple[str, int | None]:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return extract_pdf(path)
    if suffix == ".docx":
        return extract_docx(path)
    if suffix in {".txt", ".md"}:
        return path.read_text(encoding="utf-8", errors="replace"), None
    raise ExtractionError(f"Unsupported file type: {suffix}")


# Article headers: "Article 12", "Art. 12", "المادة 12", "المادة الأولى", "مادة 5"
_AR_ORDINALS = {
    normalize_arabic(k): v for k, v in {
        "الأولى": "1", "الثانية": "2", "الثالثة": "3", "الرابعة": "4", "الخامسة": "5",
        "السادسة": "6", "السابعة": "7", "الثامنة": "8", "التاسعة": "9", "العاشرة": "10",
    }.items()
}
_ARTICLE_RE = re.compile(
    r"^\s*(?:(?:Article|Art\.?)\s+(?P<fr>\d+(?:\s*(?:bis|ter|quater))?)\s*(?:[:.\-–])?"
    r"|(?:المادة|مادة)\s+(?P<ar>[0-9٠-٩]+|[\u0600-\u06FF]+)\s*(?:[:.\-–])?)\s*(?P<rest>.*)$",
    re.IGNORECASE,
)


def extract_articles(text: str) -> list[LegalArticle]:
    """Split text into articles when headers are detected. Returns [] if none found."""
    lines = text.split("\n")
    arts: list[LegalArticle] = []
    cur_num: str | None = None
    cur_lines: list[str] = []

    def flush() -> None:
        nonlocal cur_num, cur_lines
        if cur_num is not None:
            body = clean_text("\n".join(cur_lines))
            if body:
                arts.append(LegalArticle(number=cur_num, text=body))
        cur_num, cur_lines = None, []

    for ln in lines:
        m = _ARTICLE_RE.match(ln)
        if m:
            flush()
            raw = (m.group("fr") or m.group("ar") or "").strip()
            raw = normalize_arabic(raw)
            cur_num = _AR_ORDINALS.get(raw, raw)
            rest = m.group("rest").strip()
            cur_lines = [rest] if rest else []
        elif cur_num is not None:
            cur_lines.append(ln)
    flush()
    return arts


def process_file(path: Path, *, is_synthetic: bool = False, doc_type: str = "unknown",
                 title: str | None = None) -> ExtractedDocument:
    path = Path(path)
    if not path.exists():
        raise ExtractionError(f"File not found: {path}")
    raw, n_pages = extract_text(path)
    text = clean_text(raw)
    if not text:
        raise ExtractionError(f"No text extracted from {path} (scanned PDF? OCR is not implemented)")
    lang, _ = detect_language(text[:2000])
    meta = DocumentMetadata(
        doc_id=file_sha256(path)[:16],
        title=title or path.stem,
        source_path=str(path),
        doc_type=doc_type,
        language=lang,
        is_synthetic=is_synthetic,
        sha256=file_sha256(path),
        n_pages=n_pages,
    )
    return ExtractedDocument(metadata=meta, text=text, articles=extract_articles(text))
