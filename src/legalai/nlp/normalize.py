"""Text cleaning, Arabic normalization, Darja/Arabizi utilities, language detection."""
from __future__ import annotations

import re
import unicodedata

from ..schemas import Language

_TASHKEEL = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]")
_TATWEEL = "\u0640"
_ARABIC_RANGE = re.compile(r"[\u0600-\u06FF\u0750-\u077F]")
_LATIN_RANGE = re.compile(r"[A-Za-z]")
_ARABIC_INDIC = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
_ALEF_VARIANTS = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا"})
_WS = re.compile(r"\s+")
_URL = re.compile(r"https?://\S+|www\.\S+")
_REPEAT = re.compile(r"(.)\1{2,}")


def clean_text(text: str) -> str:
    """Unicode NFKC, strip control chars, collapse whitespace (keeps newlines as single \n)."""
    text = unicodedata.normalize("NFKC", text)
    text = "".join(ch for ch in text if ch in "\n\t" or unicodedata.category(ch)[0] != "C")
    text = text.replace("\t", " ")
    lines = [_WS.sub(" ", ln).strip() for ln in text.split("\n")]
    out: list[str] = []
    for ln in lines:
        if ln or (out and out[-1]):
            out.append(ln)
    return "\n".join(out).strip()


def normalize_arabic(text: str, *, strip_diacritics: bool = True, unify_alef: bool = True,
                     normalize_ya_ta: bool = True, digits_to_ascii: bool = True) -> str:
    """Light, reversible-ish Arabic normalization for retrieval/classification."""
    text = clean_text(text)
    if strip_diacritics:
        text = _TASHKEEL.sub("", text)
    text = text.replace(_TATWEEL, "")
    if unify_alef:
        text = text.translate(_ALEF_VARIANTS)
    if normalize_ya_ta:
        text = text.replace("ى", "ي").replace("ة", "ه")
    if digits_to_ascii:
        text = text.translate(_ARABIC_INDIC)
    return text


# --- Arabizi / Darja ---
# Digit-letter conventions common in Algerian Arabizi.
_ARABIZI_DIGITS = {"2": "ء", "3": "ع", "5": "خ", "6": "ط", "7": "ح", "8": "غ", "9": "ق"}
_ARABIZI_MARKERS = {
    "wach", "wesh", "chno", "chkoun", "kifach", "kifah", "kayen", "ma3lich", "mazal",
    "bezzaf", "barka", "rani", "rak", "raha", "nheb", "n7eb", "bghit", "bgit", "dir", "ndir",
    "3lach", "3la", "fi", "li", "wahed", "ydir", "tkhelles", "khdma", "dar", "hna", "ki",
    "wakt", "sahbi", "saha", "yatik", "salam", "slm", "ntaa", "ntae", "mta3", "kima",
    "7aja", "7ya", "9anoun", "9anun", "mahkma", "mohami", "warak", "wra9", "wra9a",
}
_DARJA_MARKERS_AR = {
    "واش", "كيفاش", "علاش", "شنو", "شكون", "بغيت", "راني", "ماشي", "برك", "بزاف", "ديال",
    "متاع", "نتاع", "نتاعي", "كاين", "ماكانش", "دابا", "توا", "هاذي", "هاذا", "فين", "وقتاش",
    "نحب", "نديرو", "ندير", "راهو", "راهي", "خدمة", "كيما",
}
_FRENCH_MARKERS = {
    "le", "la", "les", "des", "du", "de", "un", "une", "est", "sont", "pour", "dans", "avec",
    "que", "qui", "quel", "quelle", "quels", "comment", "puis", "peut", "droit", "loi", "article",
    "contrat", "tribunal", "je", "mon", "ma", "mes", "vous", "nous", "il", "elle", "pas", "ou",
    "et", "sur", "par", "au", "aux", "ce", "cette", "obtenir", "demande", "faire",
}
_ENGLISH_MARKERS = {
    "the", "is", "are", "what", "how", "can", "i", "my", "to", "of", "and", "for", "with", "do",
    "does", "law", "court", "contract", "article", "legal", "need", "get", "where", "which",
    "have", "has", "when", "who", "this", "that", "in", "on", "a", "an", "it", "be", "if",
}


def arabizi_to_arabic_hint(text: str) -> str:
    """Map Arabizi digit-letters to Arabic letters (lossy hint, NOT a transliteration).

    Only digits embedded in/adjacent to Latin letters are mapped, so plain numbers are preserved.
    """
    def repl(m: re.Match) -> str:
        return "".join(_ARABIZI_DIGITS.get(c, c) for c in m.group(0))

    return re.sub(r"(?<=[A-Za-z])[235-9]+|[235-9]+(?=[A-Za-z])", repl, text)


def normalize_arabizi(text: str) -> str:
    """Lowercase, remove URLs, squeeze letter repeats (waaaach -> waach), unify spacing."""
    text = clean_text(text).lower()
    text = _URL.sub(" ", text)
    text = _REPEAT.sub(r"\1\1", text)
    return _WS.sub(" ", text).strip()


def normalize_for_model(text: str) -> str:
    """Single entry point used by classifiers/retrievers: handles any supported language."""
    text = clean_text(text)
    if _ARABIC_RANGE.search(text):
        text = normalize_arabic(text)
    else:
        text = normalize_arabizi(text)
    return text


def _tokens(text: str) -> list[str]:
    return re.findall(r"[A-Za-z0-9\u0600-\u06FF']+", text.lower())


def detect_language(text: str) -> tuple[Language, dict[str, float]]:
    """Heuristic language ID for ar / darja / arabizi / fr / en. Returns (label, scores)."""
    text = clean_text(text)
    scores = {l.value: 0.0 for l in Language if l != Language.UNKNOWN}
    if not text:
        return Language.UNKNOWN, scores

    letters = [c for c in text if c.isalpha()]
    if not letters:
        return Language.UNKNOWN, scores
    n_ar = sum(1 for c in letters if _ARABIC_RANGE.match(c))
    ar_ratio = n_ar / len(letters)
    toks = _tokens(text)
    ntok = max(len(toks), 1)

    if ar_ratio > 0.5:
        norm = normalize_arabic(text)
        darja_hits = sum(1 for t in _tokens(norm) if normalize_arabic(t) in {normalize_arabic(m) for m in _DARJA_MARKERS_AR})
        darja_score = min(1.0, 3 * darja_hits / ntok)
        scores["darja"] = round(darja_score, 3)
        scores["ar"] = round(1.0 - darja_score, 3)
        return (Language.DARJA if darja_score >= 0.2 else Language.ARABIC), scores

    fr_hits = sum(1 for t in toks if t in _FRENCH_MARKERS or re.search(r"[àâçéèêëîïôûùüœ]", t))
    en_hits = sum(1 for t in toks if t in _ENGLISH_MARKERS)
    az_hits = sum(1 for t in toks if t in _ARABIZI_MARKERS or re.search(r"[A-Za-z][235-9]|[235-9][A-Za-z]", t))
    raw = {"fr": fr_hits, "en": en_hits, "arabizi": az_hits * 1.5}
    total = sum(raw.values())
    if total == 0:
        # Latin text with no marker: unknown short strings default to unknown
        return Language.UNKNOWN, scores
    for k, v in raw.items():
        scores[k] = round(v / total, 3)
    best = max(raw, key=raw.get)
    return Language(best), scores
