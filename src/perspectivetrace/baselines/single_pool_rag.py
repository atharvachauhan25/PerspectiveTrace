"""Baseline B1: Single-pool standard RAG under the matched 2,400-token evidence budget.

Retrieves from the unpartitioned pooled index, generates a single-shot PerspectiveReport
with NO partition isolation and NO auditor repair loop, then runs offline provenance,
SCS, and framing auditing solely for measurement.
"""

from __future__ import annotations

import json
import time
from collections import Counter
from typing import Any, Callable

from pydantic import ValidationError

from perspectivetrace.agents.auditor import audit_report
from perspectivetrace.agents.synthesizer import _extract_cited_ids, _format_partition_passages
from perspectivetrace.llm import LLMClient, strip_think_tags
from perspectivetrace.run_logger import RunLogger
from perspectivetrace.schemas import (
    AttemptRecord,
    Front,
    Passage,
    PerspectiveReport,
    ProvenanceTrace,
    RetrievalBundle,
    RetrievalHit,
    RunRecord,
)

B1_SYSTEM_PROMPT = """You are a standard RAG report writer analyzing retrieved news passages on a contested topic.
Output valid JSON only matching this exact structure:
{
  "query_topic": "<concise topic statement>",
  "neutral_framing": "<two-sentence neutral overview of the debate>",
  "fronts": [
    {
      "front_id": "FRONT-A",
      "partition_id": "A",
      "stance_label": "<concise label describing this perspective>",
      "reactions": [
        {
          "item_id": "R-A-01",
          "statement": "<documented argument citing exact [PASSAGE_ID]>",
          "speaker": "<speaker if explicitly named, else null>",
          "outlet": "<outlet if explicitly stated, else null>",
          "published_date": "<date if explicitly stated, else null>",
          "projected_consequence": "<source-predicted outcome ending with [PASSAGE_ID], else null>",
          "consequence_source_id": "<PASSAGE_ID if projected_consequence is non-null, else null>"
        }
      ],
      "proposals": [
        {
          "item_id": "P-A-01",
          "statement": "<explicitly proposed action/remedy ending with [PASSAGE_ID]>",
          "speaker": "<proposer if explicitly named, else null>",
          "outlet": "<outlet if explicitly stated, else null>",
          "published_date": "<date if explicitly stated, else null>",
          "projected_consequence": "<source-predicted outcome ending with [PASSAGE_ID], else null>",
          "consequence_source_id": "<PASSAGE_ID if projected_consequence is non-null, else null>"
        }
      ],
      "proposal_status": "proposals_found" | "no_proposal_found_in_retrieved_evidence"
    }
  ]
}

RULES:
1. Ground every statement in the retrieved passages below using exact inline [PASSAGE_ID] citations.
2. Use partition_id "A" for viewpoints arguing YES/support on the question and "B" for viewpoints arguing NO/oppose, ONLY if supported by the retrieved passages.
3. If a front has no concrete proposed remedy in the passages, set "proposals": [] and "proposal_status": "no_proposal_found_in_retrieved_evidence".
4. Keep "projected_consequence": null and "consequence_source_id": null unless a passage explicitly predicts an outcome.
5. Be concise: include at most 3 documented reactions and at most 2 explicitly proposed solutions per front.
6. Output JSON only, with no markdown fences or extra commentary."""


def _regroup_pooled_bundle(
    query: str,
    pooled_bundle: RetrievalBundle,
    partitions: list[str],
) -> tuple[list[RetrievalHit], RetrievalBundle]:
    """Regroup pooled hits by their true corpus partition_id without restoring equal quotas."""
    pooled_hits = [h for hs in pooled_bundle.hits_by_partition.values() for h in hs]
    hits_by_part: dict[str, list[RetrievalHit]] = {pid: [] for pid in partitions}
    for hit in pooled_hits:
        hits_by_part.setdefault(hit.passage.partition_id, []).append(hit)
    grouped = RetrievalBundle(
        query=query,
        corpus_version=pooled_bundle.corpus_version,
        index_version=pooled_bundle.index_version,
        k_per_partition=pooled_bundle.k_per_partition,
        token_budget=pooled_bundle.token_budget,
        actual_tokens=pooled_bundle.actual_tokens,
        truncated=pooled_bundle.truncated,
        hits_by_partition=hits_by_part,
    )
    return pooled_hits, grouped


def _normalize_front_partitions(
    fronts: list[Front],
    passage_to_part: dict[str, str],
    valid_partitions: list[str],
) -> list[Front]:
    """Map non-canonical front partition IDs to the majority cited partition for offline scoring."""
    valid_set = set(valid_partitions)
    allowed_ids = set(passage_to_part)
    normalized: list[Front] = []
    for idx, front in enumerate(fronts):
        pid = front.partition_id
        if pid not in valid_set:
            cited_parts = [
                passage_to_part[cid]
                for item in [*front.reactions, *front.proposals]
                for cid in _extract_cited_ids(item.statement, allowed_ids)
                if cid in passage_to_part
            ]
            if cited_parts:
                pid = Counter(cited_parts).most_common(1)[0][0]
            else:
                pid = valid_partitions[idx % len(valid_partitions)] if valid_partitions else "A"
        normalized.append(front.model_copy(update={"partition_id": pid, "front_id": f"FRONT-{pid}"}))
    return normalized


def run_b1_single_pool(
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
    """Execute Baseline B1 (single-pool standard RAG, single-shot, offline audit only)."""
    system_id = "b1_single_pool"
    ret_cfg = config.get("retrieval", {})
    prov_cfg = config.get("provenance", {})
    agent_cfg = config.get("agents", {})
    llm_cfg = config.get("llm", {})
    active_prof = str(llm_cfg.get("active_generator", ""))
    gen_model = str(llm_cfg.get("profiles", {}).get(active_prof, {}).get("model", active_prof))
    token_budget = int(ret_cfg.get("evidence_token_budget", 2400))
    partitions = list(getattr(retriever, "partitions", ["A", "B"]))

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
        pooled_bundle = retriever.retrieve_pooled(query, mode=mode, token_budget=token_budget)
        pooled_hits, grouped_bundle = _regroup_pooled_bundle(query, pooled_bundle, partitions)
        ret_latency = round(time.perf_counter() - t0, 4)
        tool_trace.append(
            {
                "node": "retrieve",
                "tool": "retrieve_pooled",
                "n_hits": len(pooled_hits),
                "counts_by_partition": {pid: len(hs) for pid, hs in grouped_bundle.hits_by_partition.items()},
                "latency_s": ret_latency,
            }
        )

        if not pooled_hits:
            record = run_logger.make_run_record(
                run_id=run_id,
                system_id=system_id,
                query_id=query_id,
                query_text=query,
                repeat_idx=repeat_idx,
                generator_model=gen_model,
                decoding_params=decoding,
                retrieval_bundle=grouped_bundle,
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
            {"role": "system", "content": B1_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Query: {query}\n\n"
                    f"Retrieved passages (pooled top-k):\n{_format_partition_passages(pooled_hits)}"
                ),
            },
        ]

        prompt_tokens = 0
        completion_tokens = 0
        gen_latency = 0.0
        raw_output = ""
        report: PerspectiveReport | None = None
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
                data["report_id"] = f"{system_id}-{query_id}-a1"
                data.setdefault("query_topic", query)
                data.setdefault("neutral_framing", f"Retrieved sources present viewpoints on: {query}.")
                data.setdefault("fronts", [])
                for f_idx, f_obj in enumerate(data["fronts"]):
                    if isinstance(f_obj, dict):
                        f_obj.setdefault("partition_id", partitions[f_idx % len(partitions)])
                        f_obj.setdefault("front_id", f"FRONT-{f_obj['partition_id']}")
                        props = f_obj.get("proposals") or []
                        f_obj["proposal_status"] = (
                            "proposals_found" if props else "no_proposal_found_in_retrieved_evidence"
                        )
                candidate = PerspectiveReport.model_validate(data)
                passage_to_part = {h.passage.passage_id: h.passage.partition_id for h in pooled_hits}
                norm_fronts = _normalize_front_partitions(candidate.fronts, passage_to_part, partitions)
                active_parts = {f.partition_id for f in norm_fronts}
                missing = [pid for pid in partitions if pid not in active_parts]
                cov_status = (
                    "insufficient_evidence"
                    if not norm_fronts
                    else ("partial" if missing else "full")
                )
                report = candidate.model_copy(
                    update={
                        "fronts": norm_fronts,
                        "coverage_status": cov_status,
                        "coverage_gaps": [f"No front extracted for partition {p}." for p in missing],
                    }
                )
                break
            except (json.JSONDecodeError, ValidationError, ValueError) as exc:
                last_err = exc
                if parse_try == 1:
                    break
                messages = [
                    *messages,
                    {"role": "assistant", "content": resp.content},
                    {
                        "role": "user",
                        "content": f"JSON schema validation failed: {exc}. Return valid JSON only.",
                    },
                ]

        if report is None:
            raise ValueError(f"B1 single-pool JSON generation failed: {last_err}")

        t_audit = time.perf_counter()
        annotated, audit, _ = audit_report(
            report,
            grouped_bundle,
            nli_scorer,
            attempt=1,
            min_ngram=int(prov_cfg.get("exact_min_ngram", 6)),
            enforce_provenance=False,
            strict_scs_gate=False,
            paraphrase_fn=paraphrase_fn,
        )
        audit_latency = round(time.perf_counter() - t_audit, 4)

        attempt = AttemptRecord(
            attempt_number=1,
            candidate_report=annotated,
            raw_output=raw_output,
            audit_report=audit,
            latency_s=round(gen_latency, 4),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )
        tool_trace.append(
            {
                "node": "b1_generate_and_offline_audit",
                "fronts": [f.partition_id for f in annotated.fronts],
                "ungrounded_count": len(audit.ungrounded_claims),
                "latency_s": round(gen_latency + audit_latency, 4),
            }
        )

        status = "approved" if audit.approved else "insufficient_evidence"
        record = run_logger.make_run_record(
            run_id=run_id,
            system_id=system_id,
            query_id=query_id,
            query_text=query,
            repeat_idx=repeat_idx,
            generator_model=gen_model,
            decoding_params=decoding,
            retrieval_bundle=grouped_bundle,
            attempts=[attempt],
            final_report=annotated if status == "approved" else None,
            status=status,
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
