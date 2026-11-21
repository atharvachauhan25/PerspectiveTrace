"""MultiOpEd adapter producing frozen-schema `Document` records (Aaditya).

Real file layout (data/MultiOpEd.csv in CogComp/MultiOpEd), checked on 21 Nov 2026,
SHA-1 154970e842cf257390d26fd9f86a84efde9be089:
  2,794 rows = 1,397 question pairs; rows i and i+1 share the same `title` (the question).
  columns: '' (row index), title, original_text, Support, replaced_text, paragraph, articles
    title          the question, e.g. "Is It Right To Tear Down Statues Some See As Problematic?"
    original_text  one-line perspective (gold summary)
    Support        "1" = argues yes to the question, "0" = argues no ("o" and "p" are typos of 0)
    replaced_text  perspective with pronouns resolved
    paragraph      ThePerspective's summary paragraph, names the author/outlet
    articles       full editorial text; 210 rows hold the literal string "N/A" (treated as missing)
Each pair has exactly one Support=1 and one Support=0 editorial.

Gold fields (original_text, replaced_text, paragraph) are never indexed. They are returned
separately as `GoldPerspective` records for evaluation only.
"""
from __future__ import annotations

import csv
import hashlib
from dataclasses import dataclass, field

from perspectivetrace.schemas import Document

STANCE_FROM_SUPPORT = {"1": "A", "0": "B", "o": "B", "p": "B"}
MISSING_MARKERS = {"", "n/a", "na", "nan", "none", "null"}
LABEL_PROVENANCE = (
    "MultiOpEd `Support` column: 1 = argues yes to its own question -> partition A; "
    "0 = argues no -> partition B. Issue-relative stance, not left/right ideology."
)


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass
class GoldPerspective:
    """Evaluation-only reference for one editorial (never enters any index)."""

    doc_id: str
    topic_id: str
    question: str
    issue_stance: str
    perspective: str
    perspective_resolved: str
    summary_paragraph: str


@dataclass
class LoadReport:
    rows: int = 0
    pairs: int = 0
    documents_kept: int = 0
    excluded_missing_text: list[str] = field(default_factory=list)
    excluded_duplicate_text: dict[str, str] = field(default_factory=dict)  # dropped doc_id -> kept doc_id
    support_typos_fixed: list[str] = field(default_factory=list)
    bad_pairs: list[str] = field(default_factory=list)


def _clean(s: str | None) -> str:
    return (s or "").strip()


def _text_or_empty(s: str | None) -> str:
    t = _clean(s)
    return "" if t.lower() in MISSING_MARKERS else t


def load_multioped(path: str, fallback_to_paragraph: bool = False
                   ) -> tuple[list[Document], list[GoldPerspective], LoadReport]:
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    rep = LoadReport(rows=len(rows))
    if len(rows) % 2:
        raise ValueError(f"expected an even number of rows (pairs), got {len(rows)}")

    docs: list[Document] = []
    gold: list[GoldPerspective] = []
    for p in range(0, len(rows), 2):
        pair = (rows[p], rows[p + 1])
        topic_id = f"MOE-{p // 2:04d}"
        q0, q1 = _clean(pair[0]["title"]), _clean(pair[1]["title"])
        sup = [_clean(r["Support"]) for r in pair]
        stances = [STANCE_FROM_SUPPORT.get(s) for s in sup]
        if q0 != q1 or sorted(x or "?" for x in stances) != ["A", "B"]:
            rep.bad_pairs.append(topic_id)
            continue
        rep.pairs += 1
        for r, s_raw, stance in zip(pair, sup, stances):
            doc_id = f"{topic_id}-{stance}"
            if s_raw in ("o", "p"):
                rep.support_typos_fixed.append(doc_id)
            gold.append(GoldPerspective(doc_id, topic_id, q0, stance, _clean(r["original_text"]),
                                        _clean(r["replaced_text"]), _clean(r["paragraph"])))
            text, field_name = _text_or_empty(r["articles"]), "articles"
            if not text and fallback_to_paragraph:
                text, field_name = _text_or_empty(r["paragraph"]), "paragraph"
            if not text:
                rep.excluded_missing_text.append(doc_id)
                continue
            docs.append(
                Document(
                    doc_id=doc_id,
                    dataset="multioped",
                    topic_id=topic_id,
                    title=q0,
                    text=text,
                    content_hash=sha256(text),
                    issue_stance=stance,
                    label_provenance=LABEL_PROVENANCE + f" Text field: {field_name}.",
                )
            )

    # Exact duplicate texts (one Ben Carson question appears twice; one article was scraped under two
    # unrelated movie questions): keep the first occurrence, drop later copies, record both ids.
    first: dict[str, str] = {}
    kept: list[Document] = []
    for d in docs:
        if d.content_hash in first:
            rep.excluded_duplicate_text[d.doc_id] = first[d.content_hash]
            continue
        first[d.content_hash] = d.doc_id
        kept.append(d)
    rep.documents_kept = len(kept)
    return kept, gold, rep
