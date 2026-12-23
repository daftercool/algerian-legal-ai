"""Format teacher/RAG rows into SFT text, including abstention examples so the model learns to refuse."""
from __future__ import annotations

import json
from pathlib import Path

SYSTEM = ("You are a legal information assistant for Algerian law. Answer only from the provided sources, cite "
          "article numbers, answer in the user's language, and say you cannot answer when the sources are "
          "insufficient. This is legal information, not legal advice.")

REFUSAL = {
    "ar": "لا تتوفر في المصادر المقدمة معلومات كافية للإجابة.",
    "darja": "ما لقيتش في المصادر معلومات كافية باش نجاوب.",
    "arabizi": "ma lqitch fel masadir ma3loumat kafya bach njawb.",
    "fr": "Les sources fournies ne contiennent pas assez d'informations pour répondre.",
    "en": "The provided sources do not contain enough information to answer.",
}


def format_example(row: dict, tokenizer=None) -> str:
    """row keys: instruction, context (optional), response, answerable (optional), language (optional)."""
    ctx = row.get("context") or ""
    answerable = row.get("answerable", True)
    response = row["response"] if answerable else REFUSAL.get(row.get("language", "en"), REFUSAL["en"])
    user = (f"SOURCES:\n{ctx}\n\nQUESTION: {row['instruction']}" if ctx else row["instruction"])
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user},
            {"role": "assistant", "content": response}]
    if tokenizer is not None and getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(msgs, tokenize=False)
    return f"### System:\n{SYSTEM}\n### User:\n{user}\n### Assistant:\n{response}"


def load_sft_rows(path: Path) -> list[dict]:
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def to_text_rows(rows: list[dict], tokenizer=None) -> list[dict]:
    return [{"text": format_example(r, tokenizer)} for r in rows]
