"""Baseline B2: AutoJourn-style neutral-merge RAG under the matched 2,400-token budget.

Retrieves balanced passages per stance partition, merges them into ONE neutral balanced
summary (fronts=[], no dilemma options, no repair loop), and runs offline provenance
tracing + neutral-framing balance auditing. Option-only metrics (SCS, stance divergence)
are explicitly absent (reported as N/A in benchmark tables, never 0).
"""

from __future__ import annotations

import json
import time
from typing import Any, Callable

from perspectivetrace.agents.auditor import audit_neutral_framing, split_claims
from perspectivetrace.agents.synthesizer import _format_partition_passages
from perspectivetrace.llm import LLMClient, strip_think_tags
from perspectivetrace.provenance.suffix_array import SuffixArrayProvenanceIndex
from perspectivetrace.run_logger import RunLogger
from perspectivetrace.schemas import (
    AttemptRecord,
    AuditReport,
    Passage,
    PerspectiveReport,
    ProvenanceTrace,
    RunRecord,
)

B2_SYSTEM_PROMPT = """You are a neutral journalistic synthesizer (AutoJourn style).
Given retrieved passages reflecting multiple viewpoints on a contested topic, write a single cohesive, neutral, balanced 3-to-5 sentence summary that integrates the debate without splitting into separate partisan cards or endorsing any side.

Output valid JSON only:
{
  "neutral_summary": "<neutral balanced summary where every sentence cites its supporting [PASSAGE_ID]>"
}

RULES:
1. Report ONLY facts, reactions, and proposals documented in the passages below.
2. End every sentence with exact inline [PASSAGE_ID] citations from the provided passages.
3. Maintain neutral, balanced framing across viewpoints without fabricating compromises or outcomes.
4. Output JSON only, with no markdown fences or extra commentary."""


def run_b2_neutral_merge(
    query: str,
    *,
    config: dict[str, Any],
    retriever: Any,
    llm: LLMClient,
    nli_scorer: Any,
    query_id: str = "q-adhoc",
    repeat_idx: int = 0,
    mode: str = "dense",
    paraphrase_fn: Callable[[str, list[Passage]], ProvenanceTrace | None] | None = None,
    logger: RunLogger | None = None,
    is_fixture: bool = False,
) -> tuple[RunRecord, list[dict[str, Any]]]:
    """Execute Baseline B2 (AutoJourn-style neutral merge, fronts=[], SCS/divergence=N/A)."""
    system_id = "b2_neutral_merge"
    ret_cfg = config.get("retrieval", {})
    prov_cfg = config.get("provenance", {})
    agent_cfg = config.get("agents", {})
    llm_cfg = config.get("llm", {})
    active_prof = str(llm_cfg.get("active_generator", ""))
    gen_model = str(llm_cfg.get("profiles", {}).get(active_prof, {}).get("model", active_prof))
    token_budget = int(ret_cfg.get("evidence_token_budget", 2400))

    run_logger = logger or RunLogger(
        f"{config.get('paths', {}).get('runs_dir', 'artifacts/runs')}/runs.jsonl",
        config,
    )
    run_id = f"{system_id}-{query_id}-r{repeat_idx}"
    decoding = {
        "temperature": float(agent_cfg.get("temperature", 0.2)),
        "max_tokens": int(agent_cfg.get("max_tokens", 2048)),
        "retrieval_mode": mode,
    }
    tool_trace: list[dict[str, Any]] = []

    try:
        t0 = time.perf_counter()
        bundle = retriever.retrieve_partitioned(query, mode=mode, token_budget=token_budget)
        ret_latency = round(time.perf_counter() - t0, 4)
        all_hits = [h for hs in bundle.hits_by_partition.values() for h in hs]
        tool_trace.append(
            {
                "node": "retrieve",
                "tool": "retrieve_partitioned",
                "n_hits": len(all_hits),
                "counts_by_partition": {pid: len(hs) for pid, hs in bundle.hits_by_partition.items()},
                "latency_s": ret_latency,
            }
        )

        if not all_hits:
            record = run_logger.make_run_record(
                run_id=run_id,
                system_id=system_id,
                query_id=query_id,
                query_text=query,
                repeat_idx=repeat_idx,
                generator_model=gen_model,
                decoding_params=decoding,
                retrieval_bundle=bundle,
                attempts=[],
                final_report=None,
                status="insufficient_evidence",
                total_latency_s=ret_latency,
                is_fixture=is_fixture,
            )
            if logger is not None:
                logger.append(record)
            return record, tool_trace

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": B2_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Query: {query}\n\n"
                    f"Retrieved passages across perspectives:\n{_format_partition_passages(all_hits)}"
                ),
            },
        ]

        prompt_tokens = 0
        completion_tokens = 0
        gen_latency = 0.0
        raw_output = ""
        summary_text = ""
        last_err: Exception | None = None

        for parse_try in range(2):
            resp = llm.chat(messages, json_mode=True)
            prompt_tokens += resp.prompt_tokens
            completion_tokens += resp.completion_tokens
            gen_latency += resp.latency_s
            raw_output = resp.content
            try:
                data = json.loads(strip_think_tags(resp.content))
                if not isinstance(data, dict):
                    raise ValueError(f"Expected JSON object, got {type(data).__name__}")
                summary_text = str(data.get("neutral_summary", "")).strip()
                if not summary_text:
                    raise ValueError("Missing or empty 'neutral_summary' field.")
                break
            except (json.JSONDecodeError, ValueError) as exc:
                last_err = exc
                if parse_try == 1:
                    break
                messages = [
                    *messages,
                    {"role": "assistant", "content": resp.content},
                    {
                        "role": "user",
                        "content": f'Validation failed: {exc}. Return JSON only: {{"neutral_summary": "..."}}.',
                    },
                ]

        if not summary_text:
            raise ValueError(f"B2 neutral-merge generation failed: {last_err}")

        t_audit = time.perf_counter()
        all_passages = [h.passage for h in all_hits]
        known_ids = {p.passage_id for p in all_passages}
        min_ngram = int(prov_cfg.get("exact_min_ngram", 6))
        sa_index = SuffixArrayProvenanceIndex(all_passages, min_ngram=min_ngram)

        traces: list[ProvenanceTrace] = []
        ungrounded: list[str] = []
        for claim in split_claims(summary_text, known_ids=known_ids):
            trace = sa_index.evaluate_claim_provenance(claim, target_partition=None)
            if trace.provenance_type == "UNGROUNDED" and paraphrase_fn is not None:
                para_trace = paraphrase_fn(claim, all_passages)
                if para_trace is not None:
                    trace = para_trace
            traces.append(trace)
            if trace.provenance_type == "UNGROUNDED":
                ungrounded.append(claim)

        empty_parts = [pid for pid, hs in bundle.hits_by_partition.items() if not hs]
        report = PerspectiveReport(
            report_id=f"{system_id}-{query_id}-a1",
            query_topic=query,
            neutral_framing=summary_text,
            fronts=[],
            coverage_status="partial" if empty_parts else "full",
            coverage_gaps=[f"No retrieved passages available for partition {p}." for p in empty_parts],
        )
        framing_audit = audit_neutral_framing(report, bundle, nli_scorer)
        report.framing_balance = framing_audit.framing_balance
        audit_latency = round(time.perf_counter() - t_audit, 4)

        audit = AuditReport(
            attempt=1,
            provenance_traces=traces,
            scs_details=[],  # Option-only metric: N/A for B2 neutral merge
            framing_audit=framing_audit,
            ungrounded_claims=ungrounded,
            rejection_reasons=[],
            approved=True,
        )
        attempt = AttemptRecord(
            attempt_number=1,
            candidate_report=report,
            raw_output=raw_output,
            audit_report=audit,
            latency_s=round(gen_latency, 4),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )
        tool_trace.append(
            {
                "node": "b2_neutral_merge_and_offline_audit",
                "n_claims": len(traces),
                "ungrounded_count": len(ungrounded),
                "framing_balance": framing_audit.framing_balance,
                "latency_s": round(gen_latency + audit_latency, 4),
            }
        )

        record = run_logger.make_run_record(
            run_id=run_id,
            system_id=system_id,
            query_id=query_id,
            query_text=query,
            repeat_idx=repeat_idx,
            generator_model=gen_model,
            decoding_params=decoding,
            retrieval_bundle=bundle,
            attempts=[attempt],
            final_report=report,
            status="approved",
            total_latency_s=round(ret_latency + gen_latency + audit_latency, 4),
            total_prompt_tokens=prompt_tokens,
            total_completion_tokens=completion_tokens,
            is_fixture=is_fixture,
        )
    except Exception as exc:
        record = run_logger.make_run_record(
            run_id=run_id,
            system_id=system_id,
            query_id=query_id,
            query_text=query,
            repeat_idx=repeat_idx,
            generator_model=gen_model,
            decoding_params=decoding,
            status="error",
            final_report=None,
            is_fixture=is_fixture,
            error_message=f"{type(exc).__name__}: {exc}",
        )

    if logger is not None:
        logger.append(record)
    return record, tool_trace
