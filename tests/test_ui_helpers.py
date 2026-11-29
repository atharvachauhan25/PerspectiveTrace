"""Offline unit tests for Streamlit UI helpers, XSS safety, palette, and blinded human eval."""

from __future__ import annotations

import csv
from pathlib import Path

from perspectivetrace.schemas import PerspectiveReport, ProvenanceTrace, RunRecord, SCSDetail
from perspectivetrace.ui.helpers import (
    PALETTE,
    PROVENANCE_STYLES,
    append_human_eval_response,
    build_blinded_eval_queue,
    format_claim_html,
    format_scs_badge,
    highlight_source_span,
    load_frozen_queries_all,
    load_reference_reports,
)


def test_highlight_source_span_escapes_xss_and_clamps_offsets() -> None:
    malicious = '<script>alert("xss")</script> Evidence span here & more.'
    start = malicious.index("Evidence span")
    html_out = highlight_source_span(malicious, (start, start + len("Evidence span")), partition_id="A")
    assert "<script>" not in html_out
    assert "&lt;script&gt;" in html_out
    assert "<mark " in html_out
    assert "Evidence span" in html_out

    # Out-of-bounds offsets must clamp without raising
    clamped = highlight_source_span("Short text", (-10, 999), partition_id="B")
    assert "<mark " in clamped
    assert "Short text" in clamped

    # None offset returns escaped plain text
    plain = highlight_source_span("<b>safe</b>", None)
    assert plain == "&lt;b&gt;safe&lt;/b&gt;"


def test_neutral_palette_and_non_color_provenance_cues() -> None:
    # Ensure no red/blue partisan hex colors in PALETTE
    all_hexes = " ".join(v for d in PALETTE.values() for v in d.values()).lower()
    for forbidden in ("#ff0000", "#dc2626", "#ef4444", "#2563eb", "#3b82f6", "#0000ff"):
        assert forbidden not in all_hexes

    for ptype, expected_sym in [("VERBATIM", "❝"), ("PARAPHRASE", "≈"), ("UNGROUNDED", "✕")]:
        assert PROVENANCE_STYLES[ptype]["symbol"] == expected_sym
        tr = ProvenanceTrace(claim_span="<test> claim", provenance_type=ptype)  # type: ignore[arg-type]
        rendered = format_claim_html(tr)
        assert expected_sym in rendered
        assert "<test>" not in rendered
        assert "&lt;test&gt;" in rendered


def test_diagnostic_scs_badges() -> None:
    pos = format_scs_badge(
        SCSDetail(position_id="R-A-1", assigned_partition="A", scs_nli=0.62, status="positive", strict_gate_pass=True)
    )
    assert "Distinct" in pos["text"]
    assert "+0.62" in pos["text"]

    rev = format_scs_badge(
        SCSDetail(
            position_id="R-A-2",
            assigned_partition="A",
            scs_nli=-0.08,
            status="review_attribution",
            strict_gate_pass=False,
        )
    )
    assert "Review Attribution" in rev["text"]
    assert "-0.08" in rev["text"]

    unavail = format_scs_badge(None)
    assert unavail["status"] == "unavailable"


def test_real_manifest_and_reference_report_loaders() -> None:
    queries = load_frozen_queries_all("artifacts/manifests/queries.json")
    assert len(queries["dev_queries"]) == 10
    assert len(queries["test_queries"]) == 30

    refs = load_reference_reports("artifacts/reference_reports")
    assert len(refs) == 5


def test_blinded_eval_queue_and_csv_roundtrip(tmp_path: Path) -> None:
    records: list[RunRecord] = []
    for q_idx in range(4):
        for sys_id in ("b1_single_pool", "b2_neutral_merge", "perspectivetrace"):
            rep = PerspectiveReport(
                report_id=f"{sys_id}-q{q_idx}",
                query_topic=f"Topic {q_idx}",
                neutral_framing="Neutral framing text.",
                fronts=[],
            )
            records.append(
                RunRecord(
                    run_id=f"{sys_id}-q{q_idx}-r0",
                    system_id=sys_id,
                    query_id=f"q{q_idx}",
                    query_text=f"Topic {q_idx}?",
                    timestamp_utc="2026-11-27T00:00:00Z",
                    git_commit="abc",
                    config_hash="hash",
                    corpus_version="v1",
                    index_version="v1",
                    generator_model="qwen/qwen3.8-27b",
                    final_report=rep,
                    status="approved",
                )
            )

    q1 = build_blinded_eval_queue(records, "E01", max_items=4)
    q1_repeat = build_blinded_eval_queue(records, "E01", max_items=4)
    assert len(q1) == 4
    # Deterministic per evaluator
    assert [x["run_id"] for x in q1] == [x["run_id"] for x in q1_repeat]
    # Zero duplicate topics per evaluator
    assert len({x["query_id"] for x in q1}) == 4
    # Blinded labels hide system_id
    assert [x["blind_label"] for x in q1] == ["Report 1", "Report 2", "Report 3", "Report 4"]

    csv_path = tmp_path / "human_eval.csv"
    append_human_eval_response(
        csv_path,
        evaluator_id="E01",
        blind_label=q1[0]["blind_label"],
        run_id=q1[0]["run_id"],
        query_id=q1[0]["query_id"],
        hidden_system_id=q1[0]["hidden_system_id"],
        scores={
            "balance": 5,
            "clarity": 4,
            "attribution_transparency": 5,
            "reaction_fidelity": 4,
            "proposal_honesty": 5,
        },
        notes="Clear verbatim spans.",
    )
    rows = list(csv.DictReader(csv_path.open("r", encoding="utf-8")))
    assert len(rows) == 1
    assert rows[0]["evaluator_id"] == "E01"
    assert rows[0]["balance"] == "5"
    assert rows[0]["hidden_system_id"] == q1[0]["hidden_system_id"]


def test_streamlit_app_renders_all_tabs_without_exception() -> None:
    from streamlit.testing.v1 import AppTest

    app_path = Path(__file__).resolve().parents[1] / "src/perspectivetrace/ui/app.py"
    at = AppTest.from_file(app_path, default_timeout=30)
    at.run()
    assert len(at.exception) == 0
    assert len(at.tabs) == 6
