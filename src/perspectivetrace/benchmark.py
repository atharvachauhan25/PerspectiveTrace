"""Crash-resumable 6-system benchmark runner and explicit-denominator summary aggregator."""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

from perspectivetrace.agents.graph import run_pipeline
from perspectivetrace.baselines.neutral_merge import run_b2_neutral_merge
from perspectivetrace.baselines.single_pool_rag import run_b1_single_pool
from perspectivetrace.llm import LLMClient
from perspectivetrace.provenance.affinity import StanceAffinityProjector
from perspectivetrace.provenance.cross_attention import CrossAttentionAligner
from perspectivetrace.provenance.paraphrase import ParaphraseVerifier
from perspectivetrace.run_logger import RunLogger
from perspectivetrace.schemas import Passage, ProvenanceTrace, RunRecord

ALL_SYSTEMS: tuple[str, ...] = (
    "b1_single_pool",
    "b2_neutral_merge",
    "perspectivetrace",
    "a1_no_partition",
    "a2_no_provenance",
    "a3_strict_scs",
)


def build_paraphrase_verifier(
    config: dict[str, Any],
    *,
    encoder: Any | None,
    nli_scorer: Any,
    use_mock_aligner: bool = False,
    aligner_device: str = "cpu",
    disable_paraphrase: bool = False,
) -> Callable[[str, list[Passage]], ProvenanceTrace | None] | None:
    """Build Atharva's calibrated Stage 3 ParaphraseVerifier (BGE + FACTOID + DeBERTa + FLAN-T5).

    Runs FLAN-T5 on CPU by default so BGE-large + DeBERTa-v3-large remain safely inside the
    6 GB RTX 4050 VRAM budget during multi-hundred-run sweeps.
    """
    if disable_paraphrase or encoder is None:
        return None
    prov_cfg = config.get("provenance", {})
    aligner = CrossAttentionAligner(
        model_name=str(prov_cfg.get("flan_t5_model", "google/flan-t5-base")),
        layers=tuple(prov_cfg.get("flan_t5_layers", [-3, -2, -1])),
        device=aligner_device,
        use_mock=use_mock_aligner,
    )
    verifier = ParaphraseVerifier(
        encoder=encoder,
        nli_scorer=nli_scorer,
        cross_attention_aligner=aligner,
        cos_threshold=float(prov_cfg.get("paraphrase_cosine_threshold", 0.82)),
        nli_threshold=float(prov_cfg.get("paraphrase_nli_threshold", 0.50)),
        coverage_threshold=float(prov_cfg.get("flan_t5_coverage_threshold", 0.40)),
        min_ngram=int(prov_cfg.get("exact_min_ngram", 6)),
    )
    return verifier.as_auditor_verifier()


def load_frozen_queries(queries_path: str | Path, split: str = "dev") -> list[dict[str, Any]]:
    """Load frozen queries from artifacts/manifests/queries.json ('dev' or 'test')."""
    raw = json.loads(Path(queries_path).read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        candidates = ("dev_queries",) if split == "dev" else ("held_out_queries", "test_queries")
        for key in candidates:
            if key in raw:
                return list(raw[key])
    if isinstance(raw, list):
        return [q for q in raw if q.get("split", split) == split]
    raise ValueError(f"Could not find split {split!r} in {queries_path}")


def run_single_system(
    system_id: str,
    query: str,
    *,
    config: dict[str, Any],
    retriever: Any,
    llm: LLMClient,
    nli_scorer: Any,
    query_id: str,
    repeat_idx: int = 0,
    mode: str = "dense",
    paraphrase_fn: Callable[[str, list[Passage]], ProvenanceTrace | None] | None = None,
    logger: RunLogger | None = None,
    is_fixture: bool = False,
) -> tuple[RunRecord, list[dict[str, Any]]]:
    """Dispatch any of the 6 benchmark systems (B1, B2, P, A1, A2, A3)."""
    if system_id == "b1_single_pool":
        return run_b1_single_pool(
            query,
            config=config,
            retriever=retriever,
            llm=llm,
            nli_scorer=nli_scorer,
            query_id=query_id,
            repeat_idx=repeat_idx,
            mode=mode,
            paraphrase_fn=paraphrase_fn,
            logger=logger,
            is_fixture=is_fixture,
        )
    if system_id == "b2_neutral_merge":
        return run_b2_neutral_merge(
            query,
            config=config,
            retriever=retriever,
            llm=llm,
            nli_scorer=nli_scorer,
            query_id=query_id,
            repeat_idx=repeat_idx,
            mode=mode,
            paraphrase_fn=paraphrase_fn,
            logger=logger,
            is_fixture=is_fixture,
        )
    return run_pipeline(
        query,
        config=config,
        retriever=retriever,
        llm=llm,
        nli_scorer=nli_scorer,
        query_id=query_id,
        system_id=system_id,
        repeat_idx=repeat_idx,
        mode=mode,
        paraphrase_fn=paraphrase_fn,
        logger=logger,
        is_fixture=is_fixture,
    )


def _safe_mean(vals: list[float]) -> float | None:
    return round(sum(vals) / len(vals), 4) if vals else None


def _count_provenance(traces: list[ProvenanceTrace]) -> dict[str, int]:
    counts = {"VERBATIM": 0, "PARAPHRASE": 0, "UNGROUNDED": 0}
    for t in traces:
        counts[t.provenance_type] = counts.get(t.provenance_type, 0) + 1
    return counts


def _provenance_rates(counts: dict[str, int]) -> dict[str, float | None]:
    total = sum(counts.values())
    if total == 0:
        return {"total_claims": 0, "grounded_rate": None, "verbatim_rate": None, "paraphrase_rate": None, "ungrounded_rate": None}
    grounded = counts["VERBATIM"] + counts["PARAPHRASE"]
    return {
        "total_claims": total,
        "grounded_rate": round(grounded / total, 4),
        "verbatim_rate": round(counts["VERBATIM"] / total, 4),
        "paraphrase_rate": round(counts["PARAPHRASE"] / total, 4),
        "ungrounded_rate": round(counts["UNGROUNDED"] / total, 4),
    }


def summarize_runs(
    records: list[RunRecord],
    *,
    nli_scorer: Any | None = None,
) -> dict[str, Any]:
    """Aggregate RunRecords per system with explicit denominators and N/A for B2 option metrics."""
    by_system: dict[str, list[RunRecord]] = defaultdict(list)
    for rec in records:
        by_system[rec.system_id].append(rec)

    projector = StanceAffinityProjector(nli_scorer=nli_scorer) if nli_scorer is not None else None
    systems_summary: dict[str, Any] = {}

    for sys_id in sorted(by_system, key=lambda s: ALL_SYSTEMS.index(s) if s in ALL_SYSTEMS else 99):
        recs = by_system[sys_id]
        n_runs = len(recs)
        n_queries = len({r.query_id for r in recs})
        status_counts = {
            "approved": sum(1 for r in recs if r.status == "approved"),
            "failed_audit": sum(1 for r in recs if r.status == "failed_audit"),
            "insufficient_evidence": sum(1 for r in recs if r.status == "insufficient_evidence"),
            "error": sum(1 for r in recs if r.status == "error"),
        }
        valid_yield = round(status_counts["approved"] / n_runs, 4) if n_runs else 0.0
        rejection_rate = round(status_counts["failed_audit"] / n_runs, 4) if n_runs else 0.0

        attempts_list = [float(len(r.attempts)) for r in recs if r.attempts]
        repairs_list = [float(max(0, len(r.attempts) - 1)) for r in recs if r.attempts]
        latencies = [r.total_latency_s for r in recs]
        prompt_toks = [float(r.total_prompt_tokens) for r in recs]
        comp_toks = [float(r.total_completion_tokens) for r in recs]

        first_draft_traces: list[ProvenanceTrace] = []
        final_traces: list[ProvenanceTrace] = []
        scs_nli_vals: list[float] = []
        scs_lex_vals: list[float] = []
        scs_pos_count = 0
        scs_eval_count = 0
        scs_strict_pass_count = 0
        framing_deltas: list[float] = []
        framing_passed = 0
        divergence_vals: list[float] = []
        stance_bleed_reports = 0
        n_reports_with_2plus_fronts = 0

        for rec in recs:
            if rec.attempts and rec.attempts[0].audit_report:
                first_draft_traces.extend(rec.attempts[0].audit_report.provenance_traces)
            last_audit = rec.attempts[-1].audit_report if rec.attempts else None
            if last_audit is not None:
                if rec.status == "approved":
                    final_traces.extend(last_audit.provenance_traces)
                if last_audit.framing_audit and last_audit.framing_audit.framing_balance is not None:
                    framing_deltas.append(last_audit.framing_audit.framing_balance)
                    if last_audit.framing_audit.passed:
                        framing_passed += 1
                if sys_id != "b2_neutral_merge" and rec.status == "approved":
                    for scs in last_audit.scs_details:
                        if scs.scs_nli is not None:
                            scs_eval_count += 1
                            scs_nli_vals.append(scs.scs_nli)
                            if scs.status == "positive":
                                scs_pos_count += 1
                            if scs.strict_gate_pass:
                                scs_strict_pass_count += 1
                        if scs.scs_lexical is not None:
                            scs_lex_vals.append(scs.scs_lexical)

            if (
                projector is not None
                and sys_id != "b2_neutral_merge"
                and rec.status == "approved"
                and rec.final_report is not None
                and rec.retrieval_bundle is not None
                and len(rec.final_report.fronts) >= 2
            ):
                n_reports_with_2plus_fronts += 1
                div_res = projector.evaluate_report(rec.final_report, rec.retrieval_bundle)
                divergence_vals.append(div_res.mean_divergence)
                if div_res.stance_bleed_flags:
                    stance_bleed_reports += 1

        first_counts = _count_provenance(first_draft_traces)
        final_counts = _count_provenance(final_traces)

        if sys_id == "b2_neutral_merge":
            scs_block: Any = "N/A"
            divergence_block: Any = "N/A"
        else:
            scs_block = {
                "n_positions_evaluated": scs_eval_count,
                "mean_scs_nli": _safe_mean(scs_nli_vals),
                "mean_scs_lexical": _safe_mean(scs_lex_vals),
                "scs_positive_rate": round(scs_pos_count / scs_eval_count, 4) if scs_eval_count else None,
                "strict_gate_pass_rate": round(scs_strict_pass_count / scs_eval_count, 4) if scs_eval_count else None,
            }
            divergence_block = {
                "n_reports_evaluated": n_reports_with_2plus_fronts,
                "mean_stance_divergence": _safe_mean(divergence_vals),
                "stance_bleed_report_rate": (
                    round(stance_bleed_reports / n_reports_with_2plus_fronts, 4)
                    if n_reports_with_2plus_fronts
                    else None
                ),
            }

        systems_summary[sys_id] = {
            "denominators": {
                "n_queries": n_queries,
                "n_runs": n_runs,
                "n_approved_reports": status_counts["approved"],
                "n_positions_scored": 0 if sys_id == "b2_neutral_merge" else scs_eval_count,
                "n_first_draft_claims": sum(first_counts.values()),
                "n_final_claims": sum(final_counts.values()),
            },
            "status_counts": status_counts,
            "valid_report_yield": valid_yield,
            "rejection_rate": rejection_rate,
            "mean_attempts": _safe_mean(attempts_list),
            "mean_repairs": _safe_mean(repairs_list),
            "mean_latency_s": _safe_mean(latencies),
            "mean_prompt_tokens": _safe_mean(prompt_toks),
            "mean_completion_tokens": _safe_mean(comp_toks),
            "first_draft_provenance": {**first_counts, **_provenance_rates(first_counts)},
            "final_report_provenance": {**final_counts, **_provenance_rates(final_counts)},
            "scs": scs_block,
            "stance_divergence": divergence_block,
            "framing": {
                "n_reports_scored": len(framing_deltas),
                "mean_framing_balance_delta": _safe_mean(framing_deltas),
                "framing_pass_rate": round(framing_passed / len(framing_deltas), 4) if framing_deltas else None,
            },
            "generator_models": sorted({r.generator_model for r in recs}),
            "config_hashes": sorted({r.config_hash for r in recs}),
        }

    return {
        "total_records": len(records),
        "systems": systems_summary,
    }


def run_benchmark(
    *,
    config: dict[str, Any],
    retriever: Any,
    llm: LLMClient,
    nli_scorer: Any,
    queries: list[dict[str, Any]],
    systems: list[str],
    repeats: int = 1,
    mode: str = "dense",
    output_path: str | Path = "artifacts/runs/benchmark.jsonl",
    summary_path: str | Path | None = None,
    paraphrase_fn: Callable[[str, list[Passage]], ProvenanceTrace | None] | None = None,
    compute_divergence: bool = True,
    max_consecutive_errors: int = 6,
    verbose: bool = True,
) -> dict[str, Any]:
    """Execute crash-resumable multi-system benchmark over frozen queries."""
    logger = RunLogger(output_path, config)
    done_keys = logger.completed_keys()
    total_jobs = len(queries) * len(systems) * repeats
    skipped = 0
    executed = 0
    consecutive_errors = 0
    aborted_early = False

    for repeat_idx in range(repeats):
        if aborted_early:
            break
        # Repeat 0 benefits from disk cache; repeats > 0 disable cache for independent draws.
        orig_cache = llm.cache_enabled
        if repeat_idx > 0:
            llm.cache_enabled = False
        try:
            for q_item in queries:
                if aborted_early:
                    break
                qid = str(q_item["query_id"])
                qtext = str(q_item["query"])
                for sys_id in systems:
                    key = (sys_id, qid, repeat_idx)
                    if key in done_keys:
                        skipped += 1
                        continue
                    rec, _ = run_single_system(
                        sys_id,
                        qtext,
                        config=config,
                        retriever=retriever,
                        llm=llm,
                        nli_scorer=nli_scorer,
                        query_id=qid,
                        repeat_idx=repeat_idx,
                        mode=mode,
                        paraphrase_fn=paraphrase_fn,
                        logger=logger,
                    )
                    done_keys.add(key)
                    executed += 1
                    consecutive_errors = consecutive_errors + 1 if rec.status == "error" else 0
                    if verbose:
                        print(
                            f"[{executed + skipped}/{total_jobs}] r={repeat_idx} {qid} | "
                            f"{sys_id:18s} -> {rec.status:14s} "
                            f"(att={len(rec.attempts)}, {rec.total_latency_s:.2f}s)",
                            file=sys.stderr,
                            flush=True,
                        )
                    if max_consecutive_errors > 0 and consecutive_errors >= max_consecutive_errors:
                        aborted_early = True
                        if verbose:
                            print(
                                f"Halting early after {consecutive_errors} consecutive errors "
                                f"(last: {rec.error_message}). Re-run after resolving quota/network.",
                                file=sys.stderr,
                                flush=True,
                            )
                        break
        finally:
            llm.cache_enabled = orig_cache

    all_records = logger.load_all()
    summary = summarize_runs(all_records, nli_scorer=nli_scorer if compute_divergence else None)
    summary["benchmark_meta"] = {
        "n_queries_requested": len(queries),
        "systems_requested": list(systems),
        "repeats_requested": repeats,
        "mode": mode,
        "executed_this_invocation": executed,
        "skipped_cached_runs": skipped,
        "log_path": str(output_path),
    }

    if summary_path is not None:
        sp = Path(summary_path)
        sp.parent.mkdir(parents=True, exist_ok=True)
        sp.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
