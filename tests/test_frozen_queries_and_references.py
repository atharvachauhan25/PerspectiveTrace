"""Gate G1 tests: frozen queries and reference reports must come from the real corpus.

Structure checks always run. Checks against the corpus text run when data/raw/MultiOpEd.csv is
present (scripts/get_multioped.sh) and are skipped otherwise.
"""

import json
import re
from pathlib import Path

import pytest

from perspectivetrace.schemas import PerspectiveReport

QUERIES = Path("artifacts/manifests/queries.json")
SPLIT = Path("artifacts/manifests/official_split_multioped.json")
LEDGER = Path("artifacts/manifests/ledger_multioped.json")
REF_DIR = Path("artifacts/reference_reports")
CSV = Path("data/raw/MultiOpEd.csv")
TOPIC = re.compile(r"^MOE-\d{4}$")
PASSAGE = re.compile(r"^(MOE-\d{4})-([AB])-p\d{3}$")
needs_data = pytest.mark.skipif(not CSV.exists(), reason="MultiOpEd.csv not downloaded")


def _queries():
    return json.loads(QUERIES.read_text(encoding="utf-8"))


def _reports():
    return {p: PerspectiveReport.model_validate_json(p.read_text(encoding="utf-8")) for p in sorted(REF_DIR.glob("*.json"))}


def test_frozen_queries_manifest():
    data = _queries()
    assert len(data["dev_queries"]) == 10, "Must have exactly 10 dev queries"
    assert len(data["held_out_queries"]) == 30, "Must have exactly 30 held-out queries"
    for q in data["dev_queries"]:
        assert {"query_id", "topic_id", "query", "opposing_stances"} <= q.keys()
    for q in data["held_out_queries"]:
        assert {"query_id", "topic_id", "query"} <= q.keys()
        assert "opposing_stances" not in q, "held-out queries must not carry gold perspectives"


def test_queries_are_real_multioped_questions_from_the_official_split():
    data, split = _queries(), json.loads(SPLIT.read_text(encoding="utf-8"))
    ledger = json.loads(LEDGER.read_text(encoding="utf-8"))
    excluded = set(ledger["excluded_missing_text"]["doc_ids"]) | set(ledger["excluded_duplicate_text"]["dropped_to_kept"])
    ids = []
    for part, key in (("dev", "dev_queries"), ("test", "held_out_queries")):
        for q in data[key]:
            tid = q["topic_id"]
            assert TOPIC.match(tid), f"{tid} is not a MultiOpEd topic id"
            assert tid in split[part], f"{tid} is not in the official {part} split"
            assert not {f"{tid}-A", f"{tid}-B"} & excluded, f"{tid} is missing an editorial"
            ids.append(tid)
    assert len(ids) == len(set(ids)) == 40
    assert not set(split["train"]) & set(ids), "no question may come from the train split"


def test_hand_reviewed_reference_reports():
    reports = _reports()
    assert len(reports) == 5, f"Must have exactly 5 reference reports, found {len(reports)}"
    dev_ids = {q["topic_id"] for q in _queries()["dev_queries"]}
    for path, report in reports.items():
        assert len(report.fronts) >= 2 and report.neutral_framing, path.name
        tid = report.report_id.removeprefix("REF-")
        assert tid in dev_ids, f"{path.name}: reference reports must be on dev questions only"
        card = report.to_legacy_dilemma_card()
        assert card["dilemma_id"] == report.report_id and len(card["options"]) >= 2
        for front in report.fronts:
            for item in front.reactions + front.proposals:
                assert item.provenance_trace, f"{item.item_id} has no source"
                for t in item.provenance_trace:
                    m = PASSAGE.match(t.source_id or "")
                    assert m and m.group(1) == tid and m.group(2) == front.partition_id, \
                        f"{path.name}: {t.source_id} is not a passage of {tid}-{front.partition_id}"
                    # human-written references must not carry made-up model scores
                    assert t.cosine_sim is None and t.nli_entailment_prob is None and t.attention_coverage is None
                assert item.scs is None


@needs_data
def test_reference_quotes_match_the_corpus_exactly():
    from perspectivetrace.data.chunker import chunk_corpus
    from perspectivetrace.data.multioped import load_multioped

    docs, _, _ = load_multioped(str(CSV))
    wanted = {r.report_id.removeprefix("REF-") for r in _reports().values()}
    passages = {p.passage_id: p for p in chunk_corpus([d for d in docs if d.topic_id in wanted])}
    for path, report in _reports().items():
        for front in report.fronts:
            for item in front.reactions + front.proposals:
                for t in item.provenance_trace:
                    s, e = t.char_offset
                    assert passages[t.source_id].text[s:e] == t.claim_span == item.statement, \
                        f"{path.name}: {item.item_id} is not a verbatim quote of {t.source_id}"
