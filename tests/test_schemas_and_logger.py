"""Tests for shared schemas, legacy Listing 1 export, config hashing, and RunLogger."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from perspectivetrace.config import compute_config_hash, load_config
from perspectivetrace.llm import strip_think_tags
from perspectivetrace.run_logger import RunLogger
from perspectivetrace.schemas import (
    DocumentedItem,
    Front,
    Passage,
    PerspectiveReport,
    ProvenanceTrace,
    RunRecord,
    SCSDetail,
)


def _sample_report() -> PerspectiveReport:
    return PerspectiveReport(
        report_id="PT-FIXTURE-001",
        query_topic="Industrial Fuel Subsidy Elimination",
        neutral_framing="Lawmakers and industry groups debate ending industrial diesel subsidies.",
        fronts=[
            Front(
                front_id="FRONT-A",
                partition_id="A",
                stance_label="Fiscal Reform",
                proposals=[
                    DocumentedItem(
                        item_id="ITEM-A1",
                        statement="Phase out fuel subsidies over three years.",
                        speaker="Finance Ministry report",
                        projected_consequence="May raise short-term freight costs.",
                        consequence_source_id="MOE-001-A-p0",
                        provenance_trace=[
                            ProvenanceTrace(
                                claim_span="Phase out fuel subsidies over three years.",
                                provenance_type="VERBATIM",
                                source_id="MOE-001-A-p0",
                                source_title="Budget Review",
                                char_offset=(12, 54),
                                ngram_len=7,
                            )
                        ],
                        scs=SCSDetail(
                            position_id="ITEM-A1",
                            assigned_partition="A",
                            own_partition_max=0.91,
                            competing_partition="B",
                            competing_partition_max=0.14,
                            scs_nli=0.77,
                            status="positive",
                            strict_gate_pass=True,
                        ),
                    )
                ],
                proposal_status="proposals_found",
            ),
            Front(
                front_id="FRONT-B",
                partition_id="B",
                stance_label="Small-Manufacturer Protection",
                reactions=[
                    DocumentedItem(
                        item_id="ITEM-B1",
                        statement="Rural transport unions warn of acute diesel price shocks.",
                        projected_consequence=None,
                        provenance_trace=[
                            ProvenanceTrace(
                                claim_span="Rural transport unions warn of acute diesel price shocks.",
                                provenance_type="PARAPHRASE",
                                source_id="MOE-001-B-p0",
                                source_title="Regional Trade Daily",
                                cosine_sim=0.87,
                                nli_entailment_prob=0.89,
                            )
                        ],
                    )
                ],
                proposals=[],
                proposal_status="no_proposal_found_in_retrieved_evidence",
            ),
        ],
    )


def test_legacy_dilemma_card_preserves_missing_proposal_and_null_consequence() -> None:
    report = _sample_report()
    card = report.to_legacy_dilemma_card()
    assert card["dilemma_id"] == "PT-FIXTURE-001"
    assert len(card["options"]) == 2

    opt_a, opt_b = card["options"]
    assert opt_a["option_id"] == "OPT-A"
    assert opt_a["projected_consequence"] == "May raise short-term freight costs."
    assert opt_a["stance_conflict_score"] == pytest.approx(0.77)
    assert opt_a["proposal_status"] == "proposals_found"
    assert opt_a["provenance_trace"][0]["char_offset"] == [12, 54]

    assert opt_b["option_id"] == "OPT-B"
    assert opt_b["projected_consequence"] is None
    assert opt_b["stance_conflict_score"] is None
    assert opt_b["proposal_status"] == "no_proposal_found_in_retrieved_evidence"
    assert opt_b["provenance_trace"][0]["nli_entailment_prob"] == pytest.approx(0.89)


def test_front_validator_rejects_inconsistent_proposal_status() -> None:
    with pytest.raises(ValidationError):
        Front(
            front_id="F1",
            partition_id="A",
            stance_label="Side A",
            proposals=[],
            proposal_status="proposals_found",
        )


def test_passage_rejects_invalid_offsets() -> None:
    with pytest.raises(ValidationError):
        Passage(
            passage_id="P1",
            doc_id="D1",
            partition_id="A",
            topic_id="T1",
            title="Title",
            text="hello",
            char_start=10,
            char_end=5,
            source="multioped",
        )


def test_run_record_prevents_failed_draft_marked_approved(tmp_path) -> None:
    cfg = load_config("config.yaml")
    logger = RunLogger(tmp_path / "runs.jsonl", cfg)

    with pytest.raises(ValidationError):
        logger.make_run_record(
            run_id="r-bad",
            system_id="P",
            query_id="q1",
            query_text="test",
            generator_model="qwen/qwen3.8-27b",
            decoding_params={"temperature": 0.2},
            status="failed_audit",
            final_report=_sample_report(),
            is_fixture=True,
        )


def test_run_logger_roundtrip_and_config_hash(tmp_path) -> None:
    cfg = load_config("config.yaml")
    h1 = compute_config_hash(cfg)
    cfg_modified_telemetry = dict(cfg)
    cfg_modified_telemetry["pilot_measured"] = {"status": "done"}
    assert compute_config_hash(cfg_modified_telemetry) == h1

    logger = RunLogger(tmp_path / "runs.jsonl", cfg)
    rec = logger.make_run_record(
        run_id="r-ok",
        system_id="P",
        query_id="q1",
        query_text="Should fuel subsidies end?",
        repeat_idx=1,
        generator_model="qwen/qwen3.8-27b",
        decoding_params={"temperature": 0.2},
        status="approved",
        final_report=_sample_report(),
        total_latency_s=1.25,
        is_fixture=True,
    )
    logger.append(rec)

    loaded = logger.load_all()
    assert len(loaded) == 1
    assert loaded[0].run_id == "r-ok"
    assert loaded[0].config_hash == h1
    assert logger.completed_keys() == {("P", "q1", 1)}


def test_strip_think_tags() -> None:
    raw = '<think>\nreasoning step 1\n</think>\n```json\n{"a": 1}\n```'
    assert strip_think_tags(raw) == '{"a": 1}'
