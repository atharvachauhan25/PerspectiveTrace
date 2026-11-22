"""LangGraph StateGraph orchestrating Decomposer -> Retrieve -> Synthesis -> Auditor."""

from __future__ import annotations

import time
from typing import Any, Callable, Literal, TypedDict

from langgraph.graph import END, START, StateGraph

from perspectivetrace.agents.auditor import audit_report
from perspectivetrace.agents.decomposer import decompose_query
from perspectivetrace.agents.synthesizer import synthesize_report
from perspectivetrace.llm import LLMClient
from perspectivetrace.run_logger import RunLogger
from perspectivetrace.schemas import (
    AttemptRecord,
    AuditReport,
    Decomposition,
    Passage,
    PerspectiveReport,
    ProvenanceTrace,
    RetrievalBundle,
    RetrievalHit,
    RunRecord,
)

SystemMode = Literal["perspectivetrace", "a1_no_partition", "a2_no_provenance", "a3_strict_scs"]


class AgentState(TypedDict):
    """Typed graph state passed between Stage 5 LangGraph nodes."""

    query_id: str
    query: str
    system_id: str
    available_partitions: list[str]
    decomposition: Decomposition | None
    retrieval_bundle: RetrievalBundle | None
    current_report: PerspectiveReport | None
    current_audit: AuditReport | None
    audit_feedback_by_partition: dict[str, list[str]]
    attempts: list[AttemptRecord]
    tool_trace: list[dict[str, Any]]
    retries: int
    max_repairs: int
    status: Literal["running", "approved", "failed_audit", "insufficient_evidence", "error"]
    total_prompt_tokens: int
    total_completion_tokens: int
    total_latency_s: float
    error_message: str | None


def _system_flags(system_id: str) -> tuple[bool, bool, bool]:
    """Return (partitioned, enforce_provenance, strict_scs_gate) for a system configuration."""
    if system_id == "perspectivetrace":
        return True, True, False
    if system_id == "a1_no_partition":
        return False, True, False
    if system_id == "a2_no_provenance":
        return True, False, False
    if system_id == "a3_strict_scs":
        return True, True, True
    raise ValueError(
        f"Unknown graph system_id {system_id!r}. Expected one of "
        "['perspectivetrace', 'a1_no_partition', 'a2_no_provenance', 'a3_strict_scs']."
    )


def build_pipeline_graph(
    *,
    retriever: Any,
    llm: LLMClient,
    nli_scorer: Any,
    config: dict[str, Any],
    mode: str = "hybrid",
    system_id: str = "perspectivetrace",
    paraphrase_fn: Callable[[str, list[Passage]], ProvenanceTrace | None] | None = None,
):
    """Compile the bounded 3-role PerspectiveTrace LangGraph workflow."""
    partitioned, enforce_provenance, strict_scs_gate = _system_flags(system_id)
    ret_cfg = config.get("retrieval", {})
    prov_cfg = config.get("provenance", {})
    proj_cfg = config.get("project", {})

    def node_decompose(state: AgentState) -> dict[str, Any]:
        decomp, resp = decompose_query(state["query"], state["available_partitions"], llm)
        trace_entry = {
            "node": "decompose",
            "tool": "decompose_query",
            "selected_partitions": decomp.selected_partitions,
            "sub_queries": decomp.sub_queries,
            "latency_s": resp.latency_s,
        }
        return {
            "decomposition": decomp,
            "total_prompt_tokens": state["total_prompt_tokens"] + resp.prompt_tokens,
            "total_completion_tokens": state["total_completion_tokens"] + resp.completion_tokens,
            "total_latency_s": round(state["total_latency_s"] + resp.latency_s, 4),
            "tool_trace": [*state["tool_trace"], trace_entry],
        }

    def node_retrieve(state: AgentState) -> dict[str, Any]:
        decomp = state["decomposition"]
        assert decomp is not None
        token_budget = int(ret_cfg.get("evidence_token_budget", 2400))
        k_per_part = int(getattr(retriever, "k", ret_cfg.get("k_per_partition", 3)))
        corpus_ver = str(getattr(retriever, "corpus_version", proj_cfg.get("corpus_version", "unfrozen")))
        index_ver = str(getattr(retriever, "index_version", proj_cfg.get("index_version", "unfrozen")))

        t0 = time.perf_counter()
        trace_entries = list(state["tool_trace"])
        hits_by_partition: dict[str, list[RetrievalHit]] = {}

        if partitioned:
            parts = decomp.selected_partitions
            per_part_budget = max(1, token_budget // max(1, len(parts)))
            for pid in parts:
                sub_q = decomp.sub_queries.get(pid, state["query"])
                hits = retriever.retrieve(sub_q, stance=pid, token_budget=per_part_budget, mode=mode)
                hits_by_partition[pid] = hits
                trace_entries.append(
                    {
                        "node": "retrieve",
                        "tool": "retrieve_partition",
                        "args": {"query": sub_q, "stance": pid, "token_budget": per_part_budget, "mode": mode},
                        "n_hits": len(hits),
                        "passage_ids": [h.passage.passage_id for h in hits],
                    }
                )
        else:
            # Ablation A1: pooled retrieval under identical total budget; regroup returned hits
            # by original partition_id without restoring equal quotas (20 Oct §10.2).
            pooled_bundle = retriever.retrieve_pooled(state["query"], mode=mode, token_budget=token_budget)
            pooled_hits = [h for hs in pooled_bundle.hits_by_partition.values() for h in hs]
            for pid in decomp.selected_partitions:
                hits_by_partition[pid] = [h for h in pooled_hits if h.passage.partition_id == pid]
            trace_entries.append(
                {
                    "node": "retrieve",
                    "tool": "retrieve_pooled",
                    "args": {"query": state["query"], "token_budget": token_budget, "mode": mode},
                    "n_hits": len(pooled_hits),
                    "counts_by_partition": {pid: len(hs) for pid, hs in hits_by_partition.items()},
                }
            )

        counter = getattr(retriever, "counter", lambda txt: len(txt.split()))
        actual_tokens = sum(counter(h.passage.text) for hs in hits_by_partition.values() for h in hs)
        bundle = RetrievalBundle(
            query=state["query"],
            corpus_version=corpus_ver,
            index_version=index_ver,
            k_per_partition=k_per_part,
            token_budget=token_budget,
            actual_tokens=actual_tokens,
            truncated=False,
            hits_by_partition=hits_by_partition,
        )
        total_hits = sum(len(hs) for hs in hits_by_partition.values())
        next_status = "insufficient_evidence" if total_hits == 0 else "running"
        return {
            "retrieval_bundle": bundle,
            "status": next_status,
            "total_latency_s": round(state["total_latency_s"] + (time.perf_counter() - t0), 4),
            "tool_trace": trace_entries,
        }

    def node_synthesize(state: AgentState) -> dict[str, Any]:
        decomp = state["decomposition"]
        bundle = state["retrieval_bundle"]
        assert decomp is not None and bundle is not None

        attempt_num = len(state["attempts"]) + 1
        report_id = f"{state['system_id']}-{state['query_id']}-a{attempt_num}"
        res = synthesize_report(
            report_id,
            decomp,
            bundle,
            llm,
            audit_feedback_by_partition=state["audit_feedback_by_partition"] or None,
            previous_report=state["current_report"],
        )
        attempt_rec = AttemptRecord(
            attempt_number=attempt_num,
            candidate_report=res.report,
            raw_output="\n\n".join(f"[{k}]\n{v}" for k, v in res.raw_outputs.items()),
            audit_report=None,
            latency_s=res.total_latency_s,
            prompt_tokens=res.total_prompt_tokens,
            completion_tokens=res.total_completion_tokens,
        )
        trace_entry = {
            "node": "synthesize",
            "attempt": attempt_num,
            "fronts": [f.partition_id for f in res.report.fronts],
            "coverage_status": res.report.coverage_status,
            "latency_s": res.total_latency_s,
        }
        return {
            "current_report": res.report,
            "attempts": [*state["attempts"], attempt_rec],
            "total_prompt_tokens": state["total_prompt_tokens"] + res.total_prompt_tokens,
            "total_completion_tokens": state["total_completion_tokens"] + res.total_completion_tokens,
            "total_latency_s": round(state["total_latency_s"] + res.total_latency_s, 4),
            "tool_trace": [*state["tool_trace"], trace_entry],
        }

    def node_audit(state: AgentState) -> dict[str, Any]:
        report = state["current_report"]
        bundle = state["retrieval_bundle"]
        assert report is not None and bundle is not None

        attempt_num = len(state["attempts"])
        t0 = time.perf_counter()
        annotated, audit, feedback = audit_report(
            report,
            bundle,
            nli_scorer,
            attempt=attempt_num,
            min_ngram=int(prov_cfg.get("exact_min_ngram", 6)),
            enforce_provenance=enforce_provenance,
            strict_scs_gate=strict_scs_gate,
            paraphrase_fn=paraphrase_fn,
        )
        audit_latency = round(time.perf_counter() - t0, 4)

        attempts = list(state["attempts"])
        attempts[-1] = attempts[-1].model_copy(
            update={"candidate_report": annotated, "audit_report": audit}
        )

        trace_entries = [
            *state["tool_trace"],
            {
                "node": "audit",
                "attempt": attempt_num,
                "tools": ["trace_claims", "score_stance_conflict", "check_neutral_framing"],
                "approved": audit.approved,
                "ungrounded_count": len(audit.ungrounded_claims),
                "framing_balance": audit.framing_audit.framing_balance if audit.framing_audit else None,
                "rejection_reasons": audit.rejection_reasons,
                "latency_s": audit_latency,
            },
        ]

        if audit.approved:
            next_status: Literal["running", "approved", "failed_audit"] = "approved"
            next_retries = state["retries"]
        elif state["retries"] < state["max_repairs"]:
            next_status = "running"
            next_retries = state["retries"] + 1
        else:
            next_status = "failed_audit"
            next_retries = state["retries"]

        return {
            "current_report": annotated,
            "current_audit": audit,
            "audit_feedback_by_partition": feedback,
            "attempts": attempts,
            "retries": next_retries,
            "status": next_status,
            "total_latency_s": round(state["total_latency_s"] + audit_latency, 4),
            "tool_trace": trace_entries,
        }

    def route_after_retrieve(state: AgentState) -> str:
        return "insufficient" if state["status"] == "insufficient_evidence" else "synthesize"

    def route_after_audit(state: AgentState) -> str:
        if state["status"] == "approved":
            return "done"
        if state["status"] == "failed_audit":
            return "done"
        return "repair"

    builder = StateGraph(AgentState)
    builder.add_node("decompose", node_decompose)
    builder.add_node("retrieve", node_retrieve)
    builder.add_node("synthesize", node_synthesize)
    builder.add_node("audit", node_audit)

    builder.add_edge(START, "decompose")
    builder.add_edge("decompose", "retrieve")
    builder.add_conditional_edges(
        "retrieve",
        route_after_retrieve,
        {"insufficient": END, "synthesize": "synthesize"},
    )
    builder.add_edge("synthesize", "audit")
    builder.add_conditional_edges(
        "audit",
        route_after_audit,
        {"repair": "synthesize", "done": END},
    )
    return builder.compile()


def run_pipeline(
    query: str,
    *,
    config: dict[str, Any],
    retriever: Any,
    llm: LLMClient,
    nli_scorer: Any,
    query_id: str = "q-adhoc",
    system_id: str = "perspectivetrace",
    repeat_idx: int = 0,
    mode: str = "hybrid",
    paraphrase_fn: Callable[[str, list[Passage]], ProvenanceTrace | None] | None = None,
    logger: RunLogger | None = None,
    is_fixture: bool = False,
) -> tuple[RunRecord, list[dict[str, Any]]]:
    """Execute the full PerspectiveTrace LangGraph workflow and return a validated RunRecord."""
    agent_cfg = config.get("agents", {})
    llm_cfg = config.get("llm", {})
    active_prof = str(llm_cfg.get("active_generator", ""))
    gen_model = str(llm_cfg.get("profiles", {}).get(active_prof, {}).get("model", active_prof))
    partitions = list(getattr(retriever, "partitions", ["A", "B"]))

    graph = build_pipeline_graph(
        retriever=retriever,
        llm=llm,
        nli_scorer=nli_scorer,
        config=config,
        mode=mode,
        system_id=system_id,
        paraphrase_fn=paraphrase_fn,
    )
    initial_state: AgentState = {
        "query_id": query_id,
        "query": query,
        "system_id": system_id,
        "available_partitions": partitions,
        "decomposition": None,
        "retrieval_bundle": None,
        "current_report": None,
        "current_audit": None,
        "audit_feedback_by_partition": {},
        "attempts": [],
        "tool_trace": [],
        "retries": 0,
        "max_repairs": int(agent_cfg.get("max_repairs", 2)),
        "status": "running",
        "total_prompt_tokens": 0,
        "total_completion_tokens": 0,
        "total_latency_s": 0.0,
        "error_message": None,
    }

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

    try:
        final_state = graph.invoke(initial_state)
        status = final_state["status"]
        if status not in {"approved", "failed_audit", "insufficient_evidence"}:
            status = "error"
        final_report = final_state["current_report"] if status == "approved" else None
        record = run_logger.make_run_record(
            run_id=run_id,
            system_id=system_id,
            query_id=query_id,
            query_text=query,
            repeat_idx=repeat_idx,
            generator_model=gen_model,
            decoding_params=decoding,
            retrieval_bundle=final_state["retrieval_bundle"],
            attempts=final_state["attempts"],
            final_report=final_report,
            status=status,
            total_latency_s=final_state["total_latency_s"],
            total_prompt_tokens=final_state["total_prompt_tokens"],
            total_completion_tokens=final_state["total_completion_tokens"],
            is_fixture=is_fixture,
            error_message=final_state["error_message"],
        )
        tool_trace = final_state["tool_trace"]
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
        tool_trace = []

    if logger is not None:
        logger.append(record)
    return record, tool_trace
