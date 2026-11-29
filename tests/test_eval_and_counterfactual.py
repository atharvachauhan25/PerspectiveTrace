"""Offline unit tests for Stage 6 metrics, CIs, Krippendorff's alpha, counterfactuals, judge, and figures."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from perspectivetrace.cli import build_parser
from perspectivetrace.config import load_config
from perspectivetrace.eval import (
    analyze_human_eval,
    bootstrap_ci,
    compare_generators,
    compute_krippendorff_alpha,
    correlate_judge_with_humans,
    evaluate_run_log,
    export_hilt_error_table,
    generate_all_figures,
    paired_bootstrap_delta,
    run_counterfactual_suite,
    run_llm_judge,
)
from perspectivetrace.llm import LLMResponse
from perspectivetrace.provenance.nli import DeBERTaNLIScorer
from perspectivetrace.run_logger import RunLogger
from perspectivetrace.schemas import (
    AttemptRecord,
    AuditReport,
    DocumentedItem,
    Front,
    Passage,
    PerspectiveReport,
    ProvenanceTrace,
    RetrievalBundle,
    RetrievalHit,
    RunRecord,
    SCSDetail,
)
from perspectivetrace.ui.helpers import append_human_eval_response


class _ScriptedLLM:
    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.cache_enabled = True
        self.calls: list[dict[str, Any]] = []

    def chat(self, messages: list[dict[str, Any]], **kwargs: Any) -> LLMResponse:
        self.calls.append({"messages": messages, **kwargs})
        text = self._responses.pop(0) if self._responses else "{}"
        return LLMResponse(
            content=text,
            tool_calls=[],
            model=str(kwargs.get("profile") or "mock-model"),
            profile=str(kwargs.get("profile") or "mock-profile"),
            prompt_tokens=80,
            completion_tokens=30,
            latency_s=0.05,
            cached=False,
            used_fallback=False,
        )


def _sample_record(sys_id: str = "perspectivetrace", qid: str = "Q1") -> tuple[RunRecord, list[Passage]]:
    p_a = Passage(
        passage_id="P-A-1",
        doc_id="D-A-1",
        partition_id="A",
        topic_id="t1",
        title="Pro Source",
        text="Clean transit subsidies lower household commuting costs and cut urban emissions sharply.",
        char_start=0,
        char_end=84,
        source="multioped",
    )
    p_b = Passage(
        passage_id="P-B-1",
        doc_id="D-B-1",
        partition_id="B",
        topic_id="t1",
        title="Con Source",
        text="Transit subsidies strain municipal budgets and often fail to boost rural ridership.",
        char_start=0,
        char_end=83,
        source="multioped",
    )
    donor_a = Passage(
        passage_id="P-A-DONOR",
        doc_id="D-A-DONOR",
        partition_id="A",
        topic_id="t_other",
        title="Off-topic Tech Source",
        text="Open-source chip designs reduce licensing costs for university robotics labs nationwide.",
        char_start=0,
        char_end=87,
        source="multioped",
    )
    bundle = RetrievalBundle(
        query="Should transit subsidies expand?",
        corpus_version="multioped-v1",
        index_version="bge-v1",
        k_per_partition=1,
        token_budget=2400,
        hits_by_partition={
            "A": [RetrievalHit(passage=p_a, score=0.9, rank=1, retriever="hybrid")],
            "B": [RetrievalHit(passage=p_b, score=0.85, rank=1, retriever="hybrid")],
        },
    )
    claim_a = "Clean transit subsidies lower household commuting costs and cut urban emissions sharply."
    claim_b = "Transit subsidies strain municipal budgets and often fail to boost rural ridership."
    rep = PerspectiveReport(
        report_id=f"{sys_id}-{qid}",
        query_topic="Should transit subsidies expand?",
        neutral_framing="Debaters weigh transit affordability against municipal budget strain.",
        fronts=[
            Front(
                front_id="FRONT-A",
                partition_id="A",
                stance_label="Support subsidies",
                reactions=[
                    DocumentedItem(
                        item_id="R-A-1",
                        statement=f"{claim_a} [P-A-1]",
                        provenance_trace=[
                            ProvenanceTrace(
                                claim_span=claim_a,
                                provenance_type="VERBATIM",
                                source_id="P-A-1",
                                char_offset=(0, len(claim_a)),
                                ngram_len=12,
                            )
                        ],
                        scs=SCSDetail(
                            position_id="R-A-1",
                            assigned_partition="A",
                            scs_nli=0.55,
                            status="positive",
                            strict_gate_pass=True,
                        ),
                    )
                ],
                proposals=[],
                proposal_status="no_proposal_found_in_retrieved_evidence",
            ),
            Front(
                front_id="FRONT-B",
                partition_id="B",
                stance_label="Oppose subsidies",
                reactions=[
                    DocumentedItem(
                        item_id="R-B-1",
                        statement=f"{claim_b} [P-B-1]",
                        provenance_trace=[
                            ProvenanceTrace(
                                claim_span=claim_b,
                                provenance_type="VERBATIM",
                                source_id="P-B-1",
                                char_offset=(0, len(claim_b)),
                                ngram_len=12,
                            )
                        ],
                        scs=SCSDetail(
                            position_id="R-B-1",
                            assigned_partition="B",
                            scs_nli=0.45,
                            status="positive",
                            strict_gate_pass=True,
                        ),
                    )
                ],
                proposals=[],
                proposal_status="no_proposal_found_in_retrieved_evidence",
            ),
        ],
    )
    audit = AuditReport(
        attempt=1,
        provenance_traces=[
            ProvenanceTrace(
                claim_span=claim_a,
                provenance_type="VERBATIM",
                source_id="P-A-1",
                char_offset=(0, len(claim_a)),
                ngram_len=12,
            ),
            ProvenanceTrace(
                claim_span="President reported 2029 US budget deficit rose 14%",
                provenance_type="UNGROUNDED",
                factoid_flags=["numeric_mismatch"],
            ),
        ],
        scs_details=[
            SCSDetail(
                position_id="R-A-1",
                assigned_partition="A",
                scs_nli=0.55,
                status="positive",
                strict_gate_pass=True,
            )
        ],
        approved=True,
    )
    rec = RunRecord(
        run_id=f"{sys_id}-{qid}-r0",
        system_id=sys_id,
        query_id=qid,
        query_text="Should transit subsidies expand?",
        timestamp_utc="2026-11-28T00:00:00Z",
        git_commit="abc",
        config_hash="cfg",
        corpus_version="multioped-v1",
        index_version="bge-v1",
        generator_model="gpt-6-sol",
        retrieval_bundle=bundle,
        attempts=[AttemptRecord(attempt_number=1, candidate_report=rep, audit_report=audit, latency_s=1.2)],
        final_report=rep,
        status="approved",
        total_latency_s=1.5,
    )
    return rec, [p_a, p_b, donor_a]


def test_bootstrap_and_krippendorff_alpha() -> None:
    ci = bootstrap_ci([0.8, 0.9, 1.0, 0.7], n_resamples=500, seed=7)
    assert ci["n"] == 4
    assert ci["ci_low"] <= ci["mean"] <= ci["ci_high"]

    delta = paired_bootstrap_delta({"q1": 1.0, "q2": 0.9, "q3": 0.8}, {"q1": 0.5, "q2": 0.6, "q3": 0.7})
    assert delta["n_paired"] == 3
    assert delta["mean_delta"] > 0

    perfect = compute_krippendorff_alpha({"E1": {"u1": 5, "u2": 2}, "E2": {"u1": 5, "u2": 2}})
    assert perfect == 1.0

    with_missing = compute_krippendorff_alpha(
        {"E1": {"u1": 5, "u2": 2, "u3": 4}, "E2": {"u1": 5, "u2": 3}, "E3": {"u2": 2, "u3": 4}}
    )
    assert with_missing is not None and 0.5 < with_missing < 1.0


def test_evaluate_run_log_hilt_human_compare_and_figures(tmp_path: Path) -> None:
    cfg = load_config("config.yaml")
    rec_p, _ = _sample_record("perspectivetrace", "Q1")
    rec_b2, _ = _sample_record("b2_neutral_merge", "Q1")
    rec_b2 = rec_b2.model_copy(
        update={
            "final_report": rec_b2.final_report.model_copy(update={"fronts": []})  # type: ignore[union-attr]
        }
    )

    log_a = tmp_path / "run_a.jsonl"
    log_b = tmp_path / "run_b.jsonl"
    RunLogger(log_a, cfg).append(rec_p)
    RunLogger(log_a, cfg).append(rec_b2)
    RunLogger(log_b, cfg).append(rec_p)

    hcsv = tmp_path / "human.csv"
    for ev, bal in [("E1", 5), ("E2", 5)]:
        append_human_eval_response(
            hcsv,
            evaluator_id=ev,
            blind_label="Report 1",
            run_id=rec_p.run_id,
            query_id="Q1",
            hidden_system_id="perspectivetrace",
            scores={"balance": bal, "clarity": 4, "attribution_transparency": 5, "reaction_fidelity": 5, "proposal_honesty": 5},
        )
    human_stats = analyze_human_eval(hcsv)
    assert human_stats["n_ratings"] == 2
    assert human_stats["n_evaluators"] == 2

    eval_res = evaluate_run_log(
        log_a,
        output_dir=tmp_path / "tables",
        prefix="t_",
        human_csv=hcsv,
        compare_logs={"genA": log_a, "genB": log_b},
        n_resamples=200,
    )
    assert (tmp_path / "tables" / "t_eval_report.json").exists()
    assert (tmp_path / "tables" / "t_tables.md").exists()
    assert (tmp_path / "tables" / "t_tables.tex").exists()
    assert eval_res["hilt_summary"]["total_ungrounded_claims"] == 2
    assert eval_res["generator_comparison"]["n_shared_queries"] == 1
    assert eval_res["summary"]["systems"]["b2_neutral_merge"]["scs"] == "N/A"

    figs = generate_all_figures(
        [rec_p, rec_b2],
        eval_res["summary"],
        retrieval_tables_dir="artifacts/tables",
        out_dir=tmp_path / "figs",
    )
    assert len(figs) == 8
    for f in figs:
        assert Path(f).exists() and Path(f).stat().st_size > 1000


def test_counterfactual_suite_all_three_conditions_and_resume(tmp_path: Path) -> None:
    cfg = load_config("config.yaml")
    rec_b1, passages = _sample_record("b1_single_pool", "Q1")
    nli = DeBERTaNLIScorer(use_mock=True)

    claim_a = "Clean transit subsidies lower household commuting costs and cut urban emissions sharply."
    b1_unp = json.dumps(
        {
            "query_topic": "Should transit subsidies expand?",
            "neutral_framing": "Balanced framing.",
            "fronts": [
                {
                    "partition_id": "A",
                    "stance_label": "Pro",
                    "reactions": [{"item_id": "R-A-1", "statement": f"{claim_a} [P-A-1]"}],
                    "proposals": [],
                    "proposal_status": "no_proposal_found_in_retrieved_evidence",
                }
            ],
        }
    )
    b1_rem = json.dumps(
        {
            "query_topic": "Should transit subsidies expand?",
            "neutral_framing": "Balanced framing.",
            "fronts": [
                {
                    "partition_id": "B",
                    "stance_label": "Con",
                    "reactions": [
                        {
                            "item_id": "R-B-1",
                            "statement": "Transit subsidies strain municipal budgets and often fail to boost rural ridership. [P-B-1]",
                        }
                    ],
                    "proposals": [],
                    "proposal_status": "no_proposal_found_in_retrieved_evidence",
                }
            ],
        }
    )
    b1_swap = json.dumps(
        {
            "query_topic": "Should transit subsidies expand?",
            "neutral_framing": "Balanced framing.",
            "fronts": [
                {
                    "partition_id": "A",
                    "stance_label": "Pro",
                    "reactions": [{"item_id": "R-A-1", "statement": f"{claim_a} [P-A-DONOR-PLANTED-1]"}],
                    "proposals": [],
                    "proposal_status": "no_proposal_found_in_retrieved_evidence",
                }
            ],
        }
    )

    llm = _ScriptedLLM([b1_unp, b1_rem, b1_swap])
    cf_log = tmp_path / "cf.jsonl"
    cf_sum = tmp_path / "cf_sum.json"
    res = run_counterfactual_suite(
        [rec_b1],
        corpus_passages=passages,
        config=cfg,
        llm=llm,  # type: ignore[arg-type]
        nli_scorer=nli,
        systems=("b1_single_pool",),
        output_jsonl=cf_log,
        summary_path=cf_sum,
        verbose=False,
    )
    stats = res["systems"]["b1_single_pool"]
    assert stats["n_eligible"] == 1
    assert stats["unperturbed_persistence_rate"] == 1.0
    assert stats["removal_unsupported_persistence_rate"] == 0.0
    assert stats["swap_post_rationalisation_final_rate"] == 1.0

    # Resume check: re-running skips completed (system_id, query_id) without calling LLM
    llm2 = _ScriptedLLM([])
    run_counterfactual_suite(
        [rec_b1],
        corpus_passages=passages,
        config=cfg,
        llm=llm2,  # type: ignore[arg-type]
        nli_scorer=nli,
        systems=("b1_single_pool",),
        output_jsonl=cf_log,
        summary_path=cf_sum,
        verbose=False,
    )
    assert len(llm2.calls) == 0


def test_llm_judge_and_cli_parsers(tmp_path: Path) -> None:
    rec1, _ = _sample_record("perspectivetrace", "Q1")
    rec2, _ = _sample_record("perspectivetrace", "Q2")
    rec3, _ = _sample_record("perspectivetrace", "Q3")

    judge_payloads = [
        json.dumps({"balance": b, "clarity": b, "attribution_transparency": b, "reaction_fidelity": b, "proposal_honesty": b, "rationale": "ok"})
        for b in (5, 3, 2)
    ]
    llm = _ScriptedLLM(judge_payloads)
    cfg = load_config("config.yaml")
    j_out = run_llm_judge(
        [rec1, rec2, rec3],
        config=cfg,
        llm=llm,  # type: ignore[arg-type]
        output_jsonl=tmp_path / "judge.jsonl",
    )
    assert len(j_out) == 3

    hcsv = tmp_path / "h.csv"
    for r, val in [(rec1, 5), (rec2, 3), (rec3, 1)]:
        append_human_eval_response(
            hcsv,
            evaluator_id="E1",
            blind_label="R",
            run_id=r.run_id,
            query_id=r.query_id,
            hidden_system_id=r.system_id,
            scores={"balance": val, "clarity": val, "attribution_transparency": val, "reaction_fidelity": val, "proposal_honesty": val},
        )
    corr = correlate_judge_with_humans(j_out, hcsv)
    assert corr["n_matched_runs"] == 3
    assert corr["correlations"]["balance"]["pearson_r"] > 0.95

    parser = build_parser()
    e_args = parser.parse_args(["evaluate", "--runs", "a.jsonl", "--llm-judge"])
    assert e_args.command == "evaluate" and e_args.llm_judge is True
    p_args = parser.parse_args(["perturb", "--runs", "a.jsonl", "--limit", "5"])
    assert p_args.command == "perturb" and p_args.limit == 5
