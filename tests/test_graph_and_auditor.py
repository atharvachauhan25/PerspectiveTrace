"""Offline end-to-end tests for LangGraph StateGraph, Auditor, repair caps, and ablations."""

from __future__ import annotations

import json
from typing import Any

from perspectivetrace.agents import run_pipeline
from perspectivetrace.config import load_config
from perspectivetrace.llm import LLMResponse
from perspectivetrace.provenance.nli import DeBERTaNLIScorer
from perspectivetrace.run_logger import RunLogger
from perspectivetrace.schemas import Passage, RetrievalBundle, RetrievalHit


class FakeLLMClient:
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
            model="fake-qwen",
            profile=profile or "fake",
            prompt_tokens=80,
            completion_tokens=40,
            latency_s=0.05,
            cached=False,
            used_fallback=False,
        )


class FakeRetriever:
    """Minimal retriever matching Aaditya's Retriever interface for graph tests."""

    def __init__(self, passages_by_part: dict[str, list[Passage]], pooled: list[Passage] | None = None):
        self.passages_by_part = passages_by_part
        self.pooled = pooled if pooled is not None else [p for ps in passages_by_part.values() for p in ps]
        self.partitions = sorted(passages_by_part)
        self.k = 1
        self.corpus_version = "fixture-v1"
        self.index_version = "fixture-idx-v1"

    @staticmethod
    def counter(text: str) -> int:
        return len(text.split())

    def retrieve(self, query: str, stance: str | None, token_budget: int, mode: str = "hybrid") -> list[RetrievalHit]:
        ps = self.passages_by_part.get(stance or "", [])
        return [RetrievalHit(passage=p, score=1.0 / (i + 1), rank=i + 1, retriever="hybrid") for i, p in enumerate(ps)]

    def retrieve_pooled(self, query: str, mode: str = "hybrid", token_budget: int = 2400) -> RetrievalBundle:
        hits = [RetrievalHit(passage=p, score=1.0 / (i + 1), rank=i + 1, retriever="hybrid") for i, p in enumerate(self.pooled)]
        return RetrievalBundle(
            query=query,
            corpus_version=self.corpus_version,
            index_version=self.index_version,
            k_per_partition=self.k,
            token_budget=token_budget,
            hits_by_partition={"pooled": hits},
        )


def _passages() -> dict[str, list[Passage]]:
    text_a = (
        "Municipal leaders should replace controversial Confederate monuments with inclusive civic memorials "
        "that reflect community values and shared urban reconciliation efforts."
    )
    text_b = (
        "Preservation scholars warn that tearing down historic monuments erases vital civic memory "
        "and prevents future generations from confronting difficult national lessons."
    )
    return {
        "A": [
            Passage(
                passage_id="MOE-0000-A-c00",
                doc_id="MOE-0000-A",
                partition_id="A",
                topic_id="MOE-0000",
                title="Remove Monuments?",
                text=text_a,
                char_start=0,
                char_end=len(text_a),
                source="multioped",
            )
        ],
        "B": [
            Passage(
                passage_id="MOE-0000-B-c00",
                doc_id="MOE-0000-B",
                partition_id="B",
                topic_id="MOE-0000",
                title="Remove Monuments?",
                text=text_b,
                char_start=0,
                char_end=len(text_b),
                source="multioped",
            )
        ],
    }


def _decomp_json() -> str:
    return json.dumps(
        {
            "issue": "Removing controversial historic monuments",
            "actors": ["Municipal leaders", "Preservation scholars"],
            "candidate_axes": ["Civic reconciliation vs. historical preservation"],
            "selected_partitions": ["A", "B"],
            "sub_queries": {"A": "replace controversial monuments", "B": "preserve historic monuments"},
        }
    )


def _valid_front_a_json() -> str:
    return json.dumps(
        {
            "front_id": "FRONT-A",
            "partition_id": "A",
            "stance_label": "Replace monuments",
            "reactions": [],
            "proposals": [
                {
                    "item_id": "P-A-01",
                    "statement": "replace controversial Confederate monuments with inclusive civic memorials [MOE-0000-A-c00].",
                }
            ],
            "proposal_status": "proposals_found",
        }
    )


def _ungrounded_front_a_json() -> str:
    return json.dumps(
        {
            "front_id": "FRONT-A",
            "partition_id": "A",
            "stance_label": "Replace monuments",
            "reactions": [
                {
                    "item_id": "R-A-01",
                    "statement": "Completely fabricated statistics claim eighty percent approve demolition immediately [MOE-0000-A-c00].",
                }
            ],
            "proposals": [],
            "proposal_status": "no_proposal_found_in_retrieved_evidence",
        }
    )


def _valid_front_b_json() -> str:
    return json.dumps(
        {
            "front_id": "FRONT-B",
            "partition_id": "B",
            "stance_label": "Preserve monuments",
            "reactions": [
                {
                    "item_id": "R-B-01",
                    "statement": "tearing down historic monuments erases vital civic memory [MOE-0000-B-c00].",
                }
            ],
            "proposals": [],
            "proposal_status": "no_proposal_found_in_retrieved_evidence",
        }
    )


def _framing_json() -> str:
    return json.dumps(
        {
            "neutral_framing": (
                "Municipal leaders and preservation scholars debate whether controversial historic monuments "
                "should be replaced with civic memorials or preserved as historical memory."
            )
        }
    )


def test_graph_approves_verbatim_first_draft(tmp_path) -> None:
    cfg = load_config("config.yaml")
    ret = FakeRetriever(_passages())
    llm = FakeLLMClient([_decomp_json(), _valid_front_a_json(), _valid_front_b_json(), _framing_json()])
    nli = DeBERTaNLIScorer(use_mock=True)
    logger = RunLogger(tmp_path / "runs.jsonl", cfg)

    rec, trace = run_pipeline(
        "Should controversial monuments be removed?",
        config=cfg,
        retriever=ret,
        llm=llm,  # type: ignore[arg-type]
        nli_scorer=nli,
        query_id="q-ok",
        logger=logger,
    )
    assert rec.status == "approved"
    assert rec.final_report is not None
    assert len(rec.attempts) == 1
    assert rec.attempts[0].audit_report is not None and rec.attempts[0].audit_report.approved is True
    assert rec.final_report.framing_balance is not None
    tools_seen = [step.get("tool") or tuple(step.get("tools", [])) for step in trace]
    assert "retrieve_partition" in tools_seen
    assert ("trace_claims", "score_stance_conflict", "check_neutral_framing") in tools_seen
    assert len(logger.load_all()) == 1


def test_graph_repairs_ungrounded_draft_and_approves() -> None:
    cfg = load_config("config.yaml")
    ret = FakeRetriever(_passages())
    llm = FakeLLMClient(
        [
            _decomp_json(),
            _ungrounded_front_a_json(),
            _valid_front_b_json(),
            _framing_json(),
            _valid_front_a_json(),
            _valid_front_b_json(),
            _framing_json(),
        ]
    )
    nli = DeBERTaNLIScorer(use_mock=True)

    rec, _ = run_pipeline(
        "Should controversial monuments be removed?",
        config=cfg,
        retriever=ret,
        llm=llm,  # type: ignore[arg-type]
        nli_scorer=nli,
        query_id="q-repair",
    )
    assert rec.status == "approved"
    assert len(rec.attempts) == 2
    assert rec.attempts[0].audit_report is not None and rec.attempts[0].audit_report.approved is False
    assert rec.attempts[1].audit_report is not None and rec.attempts[1].audit_report.approved is True
    assert rec.final_report is not None
    # Verify attempt 2 received repair feedback in Front A's prompt (call index 4)
    assert "REPAIR MODE" in llm.calls[4][-1]["content"]


def test_graph_caps_at_max_2_repairs_and_marks_failed_audit() -> None:
    cfg = load_config("config.yaml")
    ret = FakeRetriever(_passages())
    # 1 initial draft + 2 repairs = 3 attempts (3x Front A + Front B + Framing)
    responses = [_decomp_json()] + [_ungrounded_front_a_json(), _valid_front_b_json(), _framing_json()] * 3
    llm = FakeLLMClient(responses)
    nli = DeBERTaNLIScorer(use_mock=True)

    rec, _ = run_pipeline(
        "Should controversial monuments be removed?",
        config=cfg,
        retriever=ret,
        llm=llm,  # type: ignore[arg-type]
        nli_scorer=nli,
        query_id="q-fail",
    )
    assert rec.status == "failed_audit"
    assert rec.final_report is None
    assert len(rec.attempts) == 3
    assert all(a.audit_report is not None and not a.audit_report.approved for a in rec.attempts)


def test_scs_diagnostic_vs_a3_strict_gate() -> None:
    cfg = load_config("config.yaml")
    shared_fact = "National budget statistics show annual road maintenance spending rose five percent last fiscal year."
    ps = {
        "A": [
            Passage(
                passage_id="PA-0",
                doc_id="DA",
                partition_id="A",
                topic_id="T1",
                title="Budget",
                text=shared_fact,
                char_start=0,
                char_end=len(shared_fact),
                source="multioped",
            )
        ],
        "B": [
            Passage(
                passage_id="PB-0",
                doc_id="DB",
                partition_id="B",
                topic_id="T1",
                title="Budget",
                text=shared_fact + " Therefore tax hikes are unnecessary and harmful.",
                char_start=0,
                char_end=len(shared_fact) + 52,
                source="multioped",
            )
        ],
    }
    shared_front_a = json.dumps(
        {
            "front_id": "FRONT-A",
            "partition_id": "A",
            "stance_label": "Budget fact",
            "reactions": [
                {"item_id": "R-A-01", "statement": f"{shared_fact} [PA-0]"}
            ],
            "proposals": [],
            "proposal_status": "no_proposal_found_in_retrieved_evidence",
        }
    )
    shared_front_b = json.dumps(
        {
            "front_id": "FRONT-B",
            "partition_id": "B",
            "stance_label": "Tax warning",
            "reactions": [
                {
                    "item_id": "R-B-01",
                    "statement": "Therefore tax hikes are unnecessary and harmful [PB-0].",
                }
            ],
            "proposals": [],
            "proposal_status": "no_proposal_found_in_retrieved_evidence",
        }
    )

    ret = FakeRetriever(ps)
    nli = DeBERTaNLIScorer(use_mock=True)

    # Main diagnostic system keeps shared overlap (SCS == 0.0 -> review_attribution, still approved)
    rec_diag, _ = run_pipeline(
        "Budget?",
        config=cfg,
        retriever=ret,
        llm=FakeLLMClient([_decomp_json(), shared_front_a, shared_front_b, _framing_json()]),  # type: ignore[arg-type]
        nli_scorer=nli,
        system_id="perspectivetrace",
    )
    assert rec_diag.status == "approved"
    assert rec_diag.final_report is not None
    scs_a = rec_diag.final_report.fronts[0].reactions[0].scs
    assert scs_a is not None
    assert scs_a.status == "review_attribution"
    assert scs_a.strict_gate_pass is False

    # Ablation A3 enforces strict SCS > 0 and rejects after 3 attempts
    rec_strict, _ = run_pipeline(
        "Budget?",
        config=cfg,
        retriever=ret,
        llm=FakeLLMClient([_decomp_json()] + [shared_front_a, shared_front_b, _framing_json()] * 3),  # type: ignore[arg-type]
        nli_scorer=nli,
        system_id="a3_strict_scs",
    )
    assert rec_strict.status == "failed_audit"
    assert rec_strict.final_report is None
    assert len(rec_strict.attempts) == 3


def test_a2_no_provenance_approves_while_recording_ungrounded() -> None:
    cfg = load_config("config.yaml")
    ret = FakeRetriever(_passages())
    llm = FakeLLMClient([_decomp_json(), _ungrounded_front_a_json(), _valid_front_b_json(), _framing_json()])
    nli = DeBERTaNLIScorer(use_mock=True)

    rec, _ = run_pipeline(
        "Should controversial monuments be removed?",
        config=cfg,
        retriever=ret,
        llm=llm,  # type: ignore[arg-type]
        nli_scorer=nli,
        system_id="a2_no_provenance",
    )
    assert rec.status == "approved"
    assert rec.attempts[0].audit_report is not None
    assert len(rec.attempts[0].audit_report.ungrounded_claims) == 1


def test_insufficient_evidence_short_circuits() -> None:
    cfg = load_config("config.yaml")
    ret = FakeRetriever({"A": [], "B": []})
    llm = FakeLLMClient([_decomp_json()])
    nli = DeBERTaNLIScorer(use_mock=True)

    rec, _ = run_pipeline(
        "Unknown topic?",
        config=cfg,
        retriever=ret,
        llm=llm,  # type: ignore[arg-type]
        nli_scorer=nli,
    )
    assert rec.status == "insufficient_evidence"
    assert rec.final_report is None
    assert rec.attempts == []
    assert len(llm.calls) == 1
