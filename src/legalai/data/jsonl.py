"""JSONL IO, validation and document/group-aware splitting."""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Iterable, TypeVar

from pydantic import BaseModel, ValidationError

from ..exceptions import DatasetValidationError
from ..schemas import IntentExample

T = TypeVar("T", bound=BaseModel)


def write_jsonl(path: Path, rows: Iterable[BaseModel | dict]) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            d = r.model_dump(mode="json") if isinstance(r, BaseModel) else r
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
            n += 1
    return n


def load_jsonl(path: Path, model: type[T]) -> list[T]:
    """Load + validate every line. Raises DatasetValidationError listing all bad lines."""
    errors: list[str] = []
    out: list[T] = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                out.append(model.model_validate(json.loads(line)))
            except (json.JSONDecodeError, ValidationError) as e:
                errors.append(f"line {i}: {str(e).splitlines()[0]}")
    if errors:
        raise DatasetValidationError(f"{path}: {len(errors)} invalid lines: " + "; ".join(errors[:10]))
    return out


def validate_intent_dataset(rows: list[IntentExample]) -> dict:
    ids = [r.id for r in rows]
    dup = {i for i in ids if ids.count(i) > 1}
    if dup:
        raise DatasetValidationError(f"Duplicate ids: {sorted(dup)[:10]}")
    by_label: dict[str, int] = defaultdict(int)
    by_lang: dict[str, int] = defaultdict(int)
    for r in rows:
        by_label[r.label.value] += 1
        by_lang[r.language.value] += 1
    return {"n": len(rows), "by_label": dict(by_label), "by_language": dict(by_lang),
            "n_synthetic": sum(r.synthetic for r in rows)}


def _bucket(key: str, seed: int) -> float:
    h = hashlib.sha256(f"{seed}:{key}".encode()).hexdigest()
    return int(h[:8], 16) / 0xFFFFFFFF


def group_split(rows: list[IntentExample], *, val: float = 0.15, test: float = 0.15,
                seed: int = 42) -> tuple[list[IntentExample], list[IntentExample], list[IntentExample]]:
    """Deterministic split where all examples sharing a doc_group (or paraphrase family) stay together.

    Examples without doc_group are their own group. This prevents near-duplicate leakage.
    """
    groups: dict[str, list[IntentExample]] = defaultdict(list)
    for r in rows:
        groups[r.doc_group or r.id].append(r)
    # Stratify: bucket groups by the label of their first member, then allocate per label so
    # every split sees every class (a plain hash split is badly unbalanced on small data).
    by_label: dict[str, list[str]] = defaultdict(list)
    for g, items in groups.items():
        by_label[items[0].label.value].append(g)
    train, vl, te = [], [], []
    for _, gids in sorted(by_label.items()):
        gids = sorted(gids, key=lambda g: _bucket(g, seed))
        n = len(gids)
        n_te = max(1, round(n * test)) if n >= 3 else 0
        n_vl = max(1, round(n * val)) if n >= 3 else 0
        for i, g in enumerate(gids):
            (te if i < n_te else vl if i < n_te + n_vl else train).extend(groups[g])
    return train, vl, te


def split_documents(doc_ids: list[str], *, val: float = 0.15, test: float = 0.15,
                    seed: int = 42) -> dict[str, list[str]]:
    """Document-level split for corpus-based tasks (chunks of one doc never cross splits)."""
    out: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    for d in sorted(doc_ids):
        b = _bucket(d, seed)
        out["test" if b < test else "val" if b < test + val else "train"].append(d)
    return out
