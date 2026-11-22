"""Offline unit tests for Decomposer and partition-isolated Synthesis agents."""

from __future__ import annotations

import json
from typing import Any

import pytest

from perspectivetrace.agents import decompose_query, synthesize_report
from perspectivetrace.llm import LLMResponse
from perspectivetrace.schemas import Decomposition, Passage, RetrievalBundle, RetrievalHit


class FakeLLMClient:
    """Minimal scripted LLM client recording every prompt for isolation assertions."""

    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls: list[list[dict[str, Any]]] = []

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        profile: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        json_mode: bool = False,
        tools: list[dict[str, Any]] | None = None,
        allow_fallback: bool = True,
        use_cache: bool | None = None,
    ) -> LLMResponse:
        self.calls.append(messages)
        if not self._responses:
            raise AssertionError("FakeLLMClient ran out of scripted responses")
        return LLMResponse(
            content=self._responses.pop(0),
            tool_calls=[],
            model="fake-model",
            profile=profile or "fake",
            prompt_tokens=100,
            completion_tokens=50,
            latency_s=0.1,
            cached=False,
            used_fallback=False,
        )


def _make_hit(passage_id: str, partition: str, text: str) -> RetrievalHit:
    return RetrievalHit(
        passage=Passage(
            passage_id=passage_id,
            doc_id=f"DOC-{partition}",
            partition_id=partition,
            topic_id="MOE-0000",
            title=f"Title {partition}",
            text=text,
            char_start=0,
            char_end=len(text),
            source="multioped",
        ),
        score=0.9,
        rank=1,
        retriever="dense",
    )


def _sample_bundle() -> RetrievalBundle:
    return RetrievalBundle(
        query="Should industrial diesel subsidies be eliminated?",
        corpus_version="test-v1",
        index_version="test-idx-v1",
        k_per_partition=1,
        token_budget=1000,
        hits_by_partition={
            "A": [
                _make_hit(
                    "PA-1",
                    "A",
                    "SECRET_ALPHA_TEXT: The treasury proposed phasing out diesel subsidies over 36 months.",
                )
            ],
            "B": [
                _make_hit(
                    "PB-1",
                    "B",
                    "SECRET_BETA_TEXT: Rural cooperatives warned cuts would raise transport bills, offering no plan.",
                )
            ],
        },
    )


def test_decomposer_valid_output() -> None:
    payload = json.dumps(
        {
            "issue": "Elimination of industrial diesel subsidies",
            "actors": ["Treasury", "Rural cooperatives"],
            "candidate_axes": ["Fiscal savings vs. transport inflation"],
            "selected_partitions": ["A", "B"],
            "sub_queries": {
                "A": "arguments and proposals supporting fuel subsidy phase-out",
                "B": "concerns and reactions opposing fuel subsidy elimination",
            },
        }
    )
    fake = FakeLLMClient([payload])
    decomp, resp = decompose_query(
        "Should industrial diesel subsidies be eliminated?",
        ["A", "B"],
        fake,  # type: ignore[arg-type]
    )
    assert decomp.query == "Should industrial diesel subsidies be eliminated?"
    assert decomp.selected_partitions == ["A", "B"]
    assert set(decomp.sub_queries) == {"A", "B"}
    assert resp.prompt_tokens == 100


def test_decomposer_rejects_unknown_partition_and_recovers() -> None:
    bad = json.dumps(
        {
            "issue": "Fuel subsidies",
            "actors": ["Government"],
            "candidate_axes": ["Cost"],
            "selected_partitions": ["A", "C"],
            "sub_queries": {"A": "pro", "C": "invalid"},
        }
    )
    good = json.dumps(
        {
            "issue": "Fuel subsidies",
            "actors": ["Government"],
            "candidate_axes": ["Cost"],
            "selected_partitions": ["A", "B"],
            "sub_queries": {"A": "pro", "B": "con"},
        }
    )
    fake = FakeLLMClient([bad, good])
    decomp, _ = decompose_query("Fuel subsidies?", ["A", "B"], fake)  # type: ignore[arg-type]
    assert decomp.selected_partitions == ["A", "B"]
    assert len(fake.calls) == 2


def test_synthesizer_strict_partition_isolation_and_missing_proposal() -> None:
    front_a = json.dumps(
        {
            "front_id": "FRONT-A",
            "partition_id": "A",
            "stance_label": "Pro-phase-out",
            "reactions": [],
            "proposals": [
                {
                    "item_id": "P-A-01",
                    "statement": "Phasing out diesel subsidies over 36 months [PA-1].",
                    "projected_consequence": "Lowers fiscal deficit [PA-1].",
                    "consequence_source_id": "PA-1",
                }
            ],
            "proposal_status": "proposals_found",
        }
    )
    front_b = json.dumps(
        {
            "front_id": "FRONT-B",
            "partition_id": "B",
            "stance_label": "Transport cost warning",
            "reactions": [
                {
                    "item_id": "R-B-01",
                    "statement": "Rural cooperatives warned cuts would raise transport bills [PB-1].",
                    "projected_consequence": None,
                    "consequence_source_id": None,
                }
            ],
            "proposals": [],
            "proposal_status": "no_proposal_found_in_retrieved_evidence",
        }
    )
    framing = json.dumps(
        {
            "neutral_framing": (
                "Debate centers on whether to eliminate industrial diesel subsidies. "
                "One front cites a 36-month phase-out proposal while another warns of higher transport bills."
            )
        }
    )
    fake = FakeLLMClient([front_a, front_b, framing])
    decomp = Decomposition(
        query="Should industrial diesel subsidies be eliminated?",
        issue="Industrial diesel subsidy elimination",
        selected_partitions=["A", "B"],
        sub_queries={"A": "phase-out", "B": "opposition"},
    )
    result = synthesize_report("PT-01", decomp, _sample_bundle(), fake)  # type: ignore[arg-type]

    # Strict partition isolation: prompt 0 sees only A, prompt 1 sees only B.
    prompt_a = fake.calls[0][-1]["content"]
    prompt_b = fake.calls[1][-1]["content"]
    assert "SECRET_ALPHA_TEXT" in prompt_a and "SECRET_BETA_TEXT" not in prompt_a
    assert "PB-1" not in prompt_a
    assert "SECRET_BETA_TEXT" in prompt_b and "SECRET_ALPHA_TEXT" not in prompt_b
    assert "PA-1" not in prompt_b

    assert result.report.coverage_status == "full"
    assert result.report.fronts[1].proposal_status == "no_proposal_found_in_retrieved_evidence"
    assert result.report.fronts[1].reactions[0].projected_consequence is None
    card = result.report.to_legacy_dilemma_card()
    assert card["options"][1]["projected_consequence"] is None
    assert result.total_prompt_tokens == 300


def test_synthesizer_partial_and_insufficient_coverage() -> None:
    front_a = json.dumps(
        {
            "front_id": "FRONT-A",
            "partition_id": "A",
            "stance_label": "Pro-phase-out",
            "reactions": [
                {
                    "item_id": "R-A-01",
                    "statement": "Treasury supports subsidy reform [PA-1].",
                    "projected_consequence": None,
                }
            ],
            "proposals": [],
            "proposal_status": "no_proposal_found_in_retrieved_evidence",
        }
    )
    framing = json.dumps(
        {"neutral_framing": "Whether to end subsidies is debated. Only one front had retrieved hits."}
    )
    fake = FakeLLMClient([front_a, framing])
    decomp = Decomposition(
        query="Fuel subsidies?",
        issue="Fuel subsidies",
        selected_partitions=["A", "B"],
        sub_queries={"A": "pro", "B": "con"},
    )
    partial_bundle = _sample_bundle()
    partial_bundle.hits_by_partition["B"] = []

    res_partial = synthesize_report("PT-02", decomp, partial_bundle, fake)  # type: ignore[arg-type]
    assert res_partial.report.coverage_status == "partial"
    assert len(res_partial.report.coverage_gaps) == 1
    assert "partition B" in res_partial.report.coverage_gaps[0]
    assert len(fake.calls) == 2

    empty_bundle = _sample_bundle()
    empty_bundle.hits_by_partition = {"A": [], "B": []}
    fake_empty = FakeLLMClient([])
    res_empty = synthesize_report("PT-03", decomp, empty_bundle, fake_empty)  # type: ignore[arg-type]
    assert res_empty.report.coverage_status == "insufficient_evidence"
    assert len(fake_empty.calls) == 0


def test_synthesizer_repair_feedback_and_invalid_citation_guard() -> None:
    bad_citation = json.dumps(
        {
            "front_id": "FRONT-A",
            "partition_id": "A",
            "stance_label": "Pro",
            "reactions": [
                {
                    "item_id": "R-A-01",
                    "statement": "Unsupported claim citing hallucinated source [FAKE-99].",
                }
            ],
            "proposals": [],
            "proposal_status": "no_proposal_found_in_retrieved_evidence",
        }
    )
    fixed = json.dumps(
        {
            "front_id": "FRONT-A",
            "partition_id": "A",
            "stance_label": "Pro",
            "reactions": [
                {
                    "item_id": "R-A-01",
                    "statement": "The treasury proposed phasing out diesel subsidies over 36 months [PA-1].",
                }
            ],
            "proposals": [],
            "proposal_status": "no_proposal_found_in_retrieved_evidence",
        }
    )
    front_b = json.dumps(
        {
            "front_id": "FRONT-B",
            "partition_id": "B",
            "stance_label": "Con",
            "reactions": [
                {"item_id": "R-B-01", "statement": "Cuts raise transport bills [PB-1]."}
            ],
            "proposals": [],
            "proposal_status": "no_proposal_found_in_retrieved_evidence",
        }
    )
    framing = json.dumps({"neutral_framing": "Two sides debate diesel subsidies."})
    fake = FakeLLMClient([bad_citation, fixed, front_b, framing])
    decomp = Decomposition(
        query="Fuel subsidies?",
        issue="Fuel subsidies",
        selected_partitions=["A", "B"],
        sub_queries={"A": "pro", "B": "con"},
    )
    res = synthesize_report(
        "PT-04",
        decomp,
        _sample_bundle(),
        fake,  # type: ignore[arg-type]
        audit_feedback_by_partition={"A": ["Sentence lacked exact support in PA-1."]},
    )
    assert "REPAIR MODE" in fake.calls[0][-1]["content"]
    assert "Sentence lacked exact support in PA-1." in fake.calls[0][-1]["content"]
    assert len(fake.calls) == 4
    assert "[PA-1]" in res.report.fronts[0].reactions[0].statement


def test_synthesizer_preserves_editorial_brackets_inside_quotes() -> None:
    front_a = json.dumps(
        {
            "front_id": "FRONT-A",
            "partition_id": "A",
            "stance_label": "Pro",
            "reactions": [
                {
                    "item_id": "R-A-01",
                    "statement": "Officials said they fixed [it] and phased out diesel subsidies [PA-1].",
                }
            ],
            "proposals": [],
            "proposal_status": "no_proposal_found_in_retrieved_evidence",
        }
    )
    front_b = json.dumps(
        {
            "front_id": "FRONT-B",
            "partition_id": "B",
            "stance_label": "Con",
            "reactions": [
                {"item_id": "R-B-01", "statement": "Cuts raise transport bills [PB-1]."}
            ],
            "proposals": [],
            "proposal_status": "no_proposal_found_in_retrieved_evidence",
        }
    )
    framing = json.dumps({"neutral_framing": "Two sides debate diesel subsidies."})
    fake = FakeLLMClient([front_a, front_b, framing])
    decomp = Decomposition(
        query="Fuel subsidies?",
        issue="Fuel subsidies",
        selected_partitions=["A", "B"],
        sub_queries={"A": "pro", "B": "con"},
    )
    res = synthesize_report("PT-05", decomp, _sample_bundle(), fake)  # type: ignore[arg-type]
    assert "[it]" in res.report.fronts[0].reactions[0].statement
