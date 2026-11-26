"""The paraphrase calibration set must come from real dev-split sentences, kept apart from evaluation."""

import csv
import json
from pathlib import Path

import pytest

PAIRS = Path("artifacts/manifests/calibration_multioped_pairs.json")
CSV = Path("data/raw/MultiOpEd.csv")
needs_data = pytest.mark.skipif(not CSV.exists(), reason="MultiOpEd.csv not downloaded")


def _pairs():
    return json.loads(PAIRS.read_text(encoding="utf-8"))


def test_fifty_pairs_from_dev_split_outside_frozen_questions():
    pairs = _pairs()
    split = json.loads(Path("artifacts/manifests/official_split_multioped.json").read_text(encoding="utf-8"))
    frozen = json.loads(Path("artifacts/manifests/queries.json").read_text(encoding="utf-8"))
    frozen_ids = {q["topic_id"] for q in frozen["dev_queries"] + frozen["held_out_queries"]}
    assert len(pairs) == 50 and len({p["pair_id"] for p in pairs}) == 50
    for p in pairs:
        topic = p["source_provenance"]["doc_id"][:8]
        assert topic in split["dev"] and topic not in frozen_ids, p["pair_id"]
        assert p["source_provenance"]["passage_id"].startswith(p["source_provenance"]["doc_id"])


def test_blind_sheets_hide_intended_labels():
    for n in (1, 2):
        with open(f"artifacts/annotation/calibration_annotator_{n}.csv", newline="", encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 50
        assert "intended_label" not in rows[0] and "category" not in rows[0]


@needs_data
def test_sources_are_verbatim_corpus_sentences():
    from perspectivetrace.data.chunker import chunk_corpus
    from perspectivetrace.data.multioped import load_multioped

    docs, _, _ = load_multioped(str(CSV))
    wanted = {p["source_provenance"]["doc_id"] for p in _pairs()} | {
        p["claim_origin"].split(":", 1)[1].rsplit("-p", 1)[0] for p in _pairs() if p["claim_origin"].startswith("corpus:")}
    passages = {q.passage_id: q for q in chunk_corpus([d for d in docs if d.doc_id in wanted])}
    for p in _pairs():
        prov = p["source_provenance"]
        s, e = prov["char_offset"]
        assert passages[prov["passage_id"]].text[s:e] == p["source"], p["pair_id"]
        if p["claim_origin"].startswith("corpus:"):
            assert p["claim"] in passages[p["claim_origin"].split(":", 1)[1]].text, p["pair_id"]
