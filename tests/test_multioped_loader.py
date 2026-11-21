"""Day 0 tests for the MultiOpEd adapter (Completeness matrix row 1).

The synthetic-CSV tests run anywhere; the real-data tests skip when data/raw/MultiOpEd.csv is
absent (run scripts/get_multioped.sh first).
"""
from __future__ import annotations

import csv
from pathlib import Path

import pytest

from perspectivetrace.data.multioped import load_multioped

CSV = Path("data/raw/MultiOpEd.csv")
needs_data = pytest.mark.skipif(not CSV.exists(), reason="MultiOpEd.csv not downloaded (scripts/get_multioped.sh)")
HEADER = ["", "title", "original_text", "Support", "replaced_text", "paragraph", "articles"]


def _write(tmp_path, rows):
    path = tmp_path / "mini.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(HEADER)
        for i, r in enumerate(rows):
            w.writerow([i, *r])
    return str(path)


def test_synthetic_pairs_stances_typos_and_missing(tmp_path):
    path = _write(tmp_path, [
        ("Should X?", "Yes to X.", "1", "Yes to X.", "Summary yes", "Article arguing for X."),
        ("Should X?", "No to X.", "o", "No to X.", "Summary no", "Article arguing against X."),
        ("Should Y?", "Yes to Y.", "1", "Yes to Y.", "Summary y", "N/A"),
        ("Should Y?", "No to Y.", "0", "No to Y.", "Summary n", "Article arguing against Y."),
    ])
    docs, gold, rep = load_multioped(path)
    assert rep.pairs == 2 and not rep.bad_pairs
    assert [d.doc_id for d in docs] == ["MOE-0000-A", "MOE-0000-B", "MOE-0001-B"]
    assert rep.excluded_missing_text == ["MOE-0001-A"]          # literal "N/A" is missing, not text
    assert rep.support_typos_fixed == ["MOE-0000-B"]            # "o" typo read as 0
    assert len(gold) == 4 and docs[0].issue_stance == "A" and docs[0].title == "Should X?"
    assert all(d.text not in {g.perspective for g in gold} | {g.summary_paragraph for g in gold} for d in docs)


def test_synthetic_duplicates_and_bad_pairs(tmp_path):
    path = _write(tmp_path, [
        ("Q1?", "a", "1", "a", "p", "Same article text."),
        ("Q1?", "b", "0", "b", "p", "Other article."),
        ("Q2?", "c", "1", "c", "p", "Same article text."),   # exact duplicate of MOE-0000-A
        ("Q2?", "d", "0", "d", "p", "Third article."),
        ("Q3?", "e", "1", "e", "p", "x"),
        ("Q4?", "f", "0", "f", "p", "y"),                    # titles differ: not a pair
    ])
    docs, _, rep = load_multioped(path)
    assert rep.excluded_duplicate_text == {"MOE-0001-A": "MOE-0000-A"}
    assert rep.bad_pairs == ["MOE-0002"]
    assert len({d.content_hash for d in docs}) == len(docs)


@pytest.fixture(scope="module")
def loaded():
    return load_multioped(str(CSV))


@needs_data
def test_loader_counts_and_exclusions(loaded):
    docs, gold, rep = loaded
    assert rep.rows == 2794 and rep.pairs == 1397 and not rep.bad_pairs
    assert len(rep.excluded_missing_text) == 210          # articles field is the literal "N/A"
    assert len(rep.excluded_duplicate_text) == 4
    assert sorted(rep.support_typos_fixed) == ["MOE-0883-B", "MOE-1271-B"]
    assert len(docs) == 2580 and len(gold) == 2794
    assert not any(d.text.strip().upper() == "N/A" for d in docs)
    assert {d.issue_stance for d in docs} == {"A", "B"}
    assert len({d.content_hash for d in docs}) == len(docs)


@needs_data
def test_gold_fields_never_indexed(loaded):
    docs, gold, _ = loaded
    gold_texts = {g.perspective for g in gold} | {g.summary_paragraph for g in gold}
    assert all("Text field: articles" in d.label_provenance for d in docs)
    assert not any(d.text in gold_texts for d in docs)


