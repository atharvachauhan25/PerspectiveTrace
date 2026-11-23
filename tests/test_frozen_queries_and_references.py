"""Unit tests for Gate G1 Frozen Queries and Reference Reports."""

import json
from pathlib import Path
from perspectivetrace.schemas import PerspectiveReport


def test_frozen_queries_manifest():
    manifest_path = Path("artifacts/manifests/queries.json")
    assert manifest_path.exists(), "artifacts/manifests/queries.json must exist"

    with open(manifest_path, encoding="utf-8") as f:
        data = json.load(f)

    assert "dev_queries" in data
    assert "held_out_queries" in data
    assert len(data["dev_queries"]) == 10, "Must have exactly 10 dev queries"
    assert len(data["held_out_queries"]) == 30, "Must have exactly 30 held-out queries"

    # Check structure
    for q in data["dev_queries"]:
        assert "query_id" in q
        assert "topic_id" in q
        assert "query" in q
        assert "opposing_stances" in q

    for q in data["held_out_queries"]:
        assert "query_id" in q
        assert "topic_id" in q
        assert "query" in q


def test_hand_reviewed_reference_reports():
    ref_dir = Path("artifacts/reference_reports")
    assert ref_dir.exists(), "artifacts/reference_reports must exist"

    report_files = list(ref_dir.glob("*.json"))
    assert len(report_files) == 5, f"Must have exactly 5 reference reports, found {len(report_files)}"

    for rf in report_files:
        with open(rf, encoding="utf-8") as f:
            raw = f.read()
        report = PerspectiveReport.model_validate_json(raw)
        assert len(report.fronts) >= 2, f"{rf.name} must have at least 2 opposing fronts"
        assert report.neutral_framing, f"{rf.name} must have a neutral framing statement"
        
        # Verify legacy dilemma-card export roundtrip
        card = report.to_legacy_dilemma_card()
        assert card["dilemma_id"] == report.report_id
        assert len(card["options"]) >= 2
