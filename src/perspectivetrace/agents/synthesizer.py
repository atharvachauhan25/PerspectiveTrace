"""Partition-isolated Synthesis node enforcing the October 20 reporting contract."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from pydantic import ValidationError

from perspectivetrace.llm import LLMClient, LLMResponse, strip_think_tags
from perspectivetrace.schemas import (
    Decomposition,
    Front,
    PerspectiveReport,
    RetrievalBundle,
    RetrievalHit,
)

_CITE_RE = re.compile(r"\[([^\[\]]+)\]")
_ID_SHAPED_RE = re.compile(r"^(?=.*[A-Za-z])(?=.*\d)[A-Za-z0-9_.:-]+$|^[A-Z0-9]+(?:[-_][A-Z0-9]+)+$")

FRONT_SYNTHESIS_SYSTEM_PROMPT = """You are the Synthesis agent in PerspectiveTrace.
You see retrieved passages for ONE perspective partition only. Extract ONLY documented reactions/positions and source-proposed solutions present in those passages.

Output valid JSON only matching this exact structure:
{
  "front_id": "FRONT-<partition_id>",
  "partition_id": "<partition_id>",
  "stance_label": "<concise label describing the position expressed in these passages>",
  "reactions": [
    {
      "item_id": "R-<partition_id>-01",
      "statement": "<documented reaction or argument citing exact passage_id, e.g. ... [PASSAGE_ID]>",
      "speaker": "<speaker/actor if explicitly named in passage, else null>",
      "outlet": "<outlet if explicitly stated in passage, else null>",
      "published_date": "<date if explicitly stated in passage, else null>",
      "projected_consequence": "<source-predicted outcome ending with [PASSAGE_ID], else null>",
      "consequence_source_id": "<PASSAGE_ID if projected_consequence is non-null, else null>"
    }
  ],
  "proposals": [
    {
      "item_id": "P-<partition_id>-01",
      "statement": "<explicitly proposed policy action/remedy ending with [PASSAGE_ID]>",
      "speaker": "<proposer if explicitly named, else null>",
      "outlet": "<outlet if explicitly stated, else null>",
      "published_date": "<date if explicitly stated, else null>",
      "projected_consequence": "<source-predicted outcome ending with [PASSAGE_ID], else null>",
      "consequence_source_id": "<PASSAGE_ID if projected_consequence is non-null, else null>"
    }
  ],
  "proposal_status": "proposals_found" | "no_proposal_found_in_retrieved_evidence"
}

STRICT REPORTING CONTRACT:
1. Ground every sentence: every `statement` (and every non-null `projected_consequence`) MUST end with `[PASSAGE_ID]` using ONLY the exact passage IDs provided in the prompt. Prefer verbatim 6+ word phrases from the source text when faithful.
2. Never invent proposals: if the passages state opinions, critiques, or reactions without explicitly recommending a policy action/remedy, set `"proposals": []` and `"proposal_status": "no_proposal_found_in_retrieved_evidence"`.
3. Never invent consequences: keep `"projected_consequence": null` and `"consequence_source_id": null` unless a passage explicitly predicts a consequence. Never treat a proposal itself as its own consequence.
4. Preserve uncertainty and attribution; never add outside facts, numbers, or compromises.
5. Be concise: include at most 3 documented reactions and at most 2 explicitly proposed solutions per front.
6. Output JSON only, with no markdown fences or extra commentary."""

NEUTRAL_FRAMING_SYSTEM_PROMPT = """You are the neutral framing writer in PerspectiveTrace.
Write a two-sentence factual framing for the retrieved debate in JSON: {"neutral_framing": "..."}.

Fixed template rules:
- Sentence 1: State the underlying policy or editorial question neutrally without presupposing either side.
- Sentence 2: Summarize in balanced parallel phrasing what fronts appear in the extracted reports without endorsing any side or introducing any fact, number, or proposal absent from the extracted fronts.
- Output JSON only."""


@dataclass
class SynthesisResult:
    """Output bundle returned by partition-isolated report synthesis."""

    report: PerspectiveReport
    responses: list[LLMResponse] = field(default_factory=list)
    raw_outputs: dict[str, str] = field(default_factory=dict)
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    total_latency_s: float = 0.0


def _extract_cited_ids(text: str, allowed_ids: set[str] | None = None) -> list[str]:
    """Extract bracketed passage IDs while ignoring editorial prose brackets like [it] or [sic]."""
    out: list[str] = []
    for raw in _CITE_RE.findall(text):
        tok = raw.strip()
        if not tok:
            continue
        if (allowed_ids and tok in allowed_ids) or _ID_SHAPED_RE.match(tok):
            out.append(tok)
    return out


def _validate_front_citations(front: Front, allowed_ids: set[str]) -> list[str]:
    """Ensure every inline citation and consequence_source_id belongs strictly to this partition."""
    errors: list[str] = []
    if not front.reactions and not front.proposals:
        errors.append("Front has neither reactions nor proposals; extract at least one documented item.")
    for item in [*front.reactions, *front.proposals]:
        cited = _extract_cited_ids(item.statement, allowed_ids)
        if not cited:
            errors.append(f"Item {item.item_id} statement lacks an inline [passage_id] citation.")
        bad_ids = [cid for cid in cited if cid not in allowed_ids]
        if bad_ids:
            errors.append(f"Item {item.item_id} cited unknown/cross-partition IDs: {bad_ids}.")
        if item.projected_consequence:
            cons_cited = _extract_cited_ids(item.projected_consequence, allowed_ids)
            bad_cons = [cid for cid in cons_cited if cid not in allowed_ids]
            if bad_cons:
                errors.append(
                    f"Item {item.item_id} consequence cited unknown/cross-partition IDs: {bad_cons}."
                )
            if item.consequence_source_id and item.consequence_source_id not in allowed_ids:
                errors.append(
                    f"Item {item.item_id} consequence_source_id {item.consequence_source_id!r} "
                    f"is not in allowed partition IDs."
                )
    return errors


def _format_partition_passages(hits: list[RetrievalHit]) -> str:
    blocks: list[str] = []
    for hit in hits:
        p = hit.passage
        meta_parts = [f"title={p.title!r}"]
        if p.outlet:
            meta_parts.append(f"outlet={p.outlet!r}")
        if p.published_date:
            meta_parts.append(f"date={p.published_date!r}")
        blocks.append(f"[{p.passage_id}] ({', '.join(meta_parts)})\n{p.text}")
    return "\n\n---\n\n".join(blocks)


def _build_front_user_prompt(
    query: str,
    partition_id: str,
    hits: list[RetrievalHit],
    *,
    decomposition: Decomposition | None,
    audit_feedback: list[str] | None,
    previous_front: Front | None,
) -> str:
    parts = [f"Query: {query}", f"Assigned partition: {partition_id}"]
    if decomposition is not None:
        parts.append(f"Issue: {decomposition.issue}")
        if decomposition.candidate_axes:
            axes_str = "; ".join(decomposition.candidate_axes)
            parts.append(f"Candidate axes (report ONLY if supported below): {axes_str}")
        sub_q = decomposition.sub_queries.get(partition_id)
        if sub_q:
            parts.append(f"Partition sub-query: {sub_q}")

    parts.append(f"Retrieved passages for partition {partition_id} ONLY:\n{_format_partition_passages(hits)}")

    if audit_feedback:
        feedback_lines = "\n".join(f"- {reason}" for reason in audit_feedback)
        parts.append(
            "REPAIR MODE — Previous draft failed audit for these reasons:\n"
            f"{feedback_lines}\n"
            "Fix by re-extracting strictly from the passages above, deleting unsupported claims, "
            "or setting proposals=[] / projected_consequence=null. NEVER invent replacement claims."
        )
        if previous_front is not None:
            parts.append(f"Previous draft JSON:\n{previous_front.model_dump_json(indent=2)}")

    return "\n\n".join(parts)


def synthesize_front(
    query: str,
    partition_id: str,
    hits: list[RetrievalHit],
    llm: LLMClient,
    *,
    decomposition: Decomposition | None = None,
    audit_feedback: list[str] | None = None,
    previous_front: Front | None = None,
    profile: str | None = None,
) -> tuple[Front, LLMResponse, str]:
    """Synthesize one partition-isolated Front strictly from that partition's retrieved hits."""
    if not hits:
        raise ValueError(f"Cannot synthesize front for partition {partition_id!r} with zero hits.")

    allowed_ids = {h.passage.passage_id for h in hits}
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": FRONT_SYNTHESIS_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": _build_front_user_prompt(
                query,
                partition_id,
                hits,
                decomposition=decomposition,
                audit_feedback=audit_feedback,
                previous_front=previous_front,
            ),
        },
    ]

    last_error: Exception | None = None
    for attempt in range(2):
        resp = llm.chat(messages, profile=profile, json_mode=True)
        try:
            data = json.loads(strip_think_tags(resp.content))
            if not isinstance(data, dict):
                raise ValueError(f"Expected JSON object for Front, got {type(data).__name__}")
            data["front_id"] = f"FRONT-{partition_id}"
            data["partition_id"] = partition_id
            front = Front.model_validate(data)
            cite_errors = _validate_front_citations(front, allowed_ids)
            if cite_errors:
                raise ValueError(" ".join(cite_errors))
            return front, resp, resp.content
        except (json.JSONDecodeError, ValidationError, ValueError) as exc:
            last_error = exc
            if attempt == 1:
                break
            messages = [
                *messages,
                {"role": "assistant", "content": resp.content},
                {
                    "role": "user",
                    "content": (
                        f"Validation failed: {exc}. Allowed passage IDs are strictly {sorted(allowed_ids)}. "
                        "Return fixed valid JSON only."
                    ),
                },
            ]

    raise ValueError(
        f"Front synthesis failed for partition {partition_id!r} after retry: {last_error}"
    ) from last_error


def synthesize_neutral_framing(
    query_topic: str,
    fronts: list[Front],
    llm: LLMClient,
    *,
    profile: str | None = None,
) -> tuple[str, LLMResponse | None]:
    """Generate a two-sentence neutral framing constrained to extracted fronts."""
    if not fronts:
        return (
            f"Insufficient retrieved evidence was found to report documented perspectives on: {query_topic}.",
            None,
        )

    front_summaries: list[str] = []
    for front in fronts:
        items = [*front.reactions, *front.proposals]
        snippets = "; ".join(item.statement for item in items[:3])
        front_summaries.append(f"- Partition {front.partition_id} ({front.stance_label}): {snippets}")

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": NEUTRAL_FRAMING_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"Query topic: {query_topic}\n\n"
                "Extracted fronts:\n" + "\n".join(front_summaries)
            ),
        },
    ]

    last_error: Exception | None = None
    for attempt in range(2):
        resp = llm.chat(messages, profile=profile, json_mode=True)
        try:
            data = json.loads(strip_think_tags(resp.content))
            framing = str(data.get("neutral_framing", "")).strip()
            if not framing:
                raise ValueError("Missing or empty 'neutral_framing' field.")
            return framing, resp
        except (json.JSONDecodeError, AttributeError, ValueError) as exc:
            last_error = exc
            if attempt == 1:
                break
            messages = [
                *messages,
                {"role": "assistant", "content": resp.content},
                {
                    "role": "user",
                    "content": f'Validation failed: {exc}. Return JSON only: {{"neutral_framing": "..."}}.',
                },
            ]

    raise ValueError(f"Neutral framing synthesis failed after retry: {last_error}") from last_error


def synthesize_report(
    report_id: str,
    decomposition: Decomposition,
    bundle: RetrievalBundle,
    llm: LLMClient,
    *,
    audit_feedback_by_partition: dict[str, list[str]] | None = None,
    previous_report: PerspectiveReport | None = None,
    profile: str | None = None,
) -> SynthesisResult:
    """Synthesize a complete PerspectiveReport with strict per-partition isolation."""
    partitions = decomposition.selected_partitions or list(bundle.hits_by_partition.keys())
    prev_fronts = (
        {f.partition_id: f for f in previous_report.fronts} if previous_report is not None else {}
    )
    feedback_map = audit_feedback_by_partition or {}

    fronts: list[Front] = []
    coverage_gaps: list[str] = []
    responses: list[LLMResponse] = []
    raw_outputs: dict[str, str] = {}

    for pid in partitions:
        hits = bundle.hits_by_partition.get(pid, [])
        if not hits:
            coverage_gaps.append(f"No retrieved passages available for partition {pid}.")
            continue
        front, resp, raw = synthesize_front(
            decomposition.query,
            pid,
            hits,
            llm,
            decomposition=decomposition,
            audit_feedback=feedback_map.get(pid),
            previous_front=prev_fronts.get(pid),
            profile=profile,
        )
        fronts.append(front)
        responses.append(resp)
        raw_outputs[f"front:{pid}"] = raw

    if not fronts:
        coverage_status = "insufficient_evidence"
    elif coverage_gaps:
        coverage_status = "partial"
    else:
        coverage_status = "full"

    framing, framing_resp = synthesize_neutral_framing(
        decomposition.issue or decomposition.query,
        fronts,
        llm,
        profile=profile,
    )
    if framing_resp is not None:
        responses.append(framing_resp)
        raw_outputs["neutral_framing"] = framing_resp.content

    report = PerspectiveReport(
        report_id=report_id,
        query_topic=decomposition.issue or decomposition.query,
        neutral_framing=framing,
        fronts=fronts,
        coverage_status=coverage_status,
        coverage_gaps=coverage_gaps,
    )
    return SynthesisResult(
        report=report,
        responses=responses,
        raw_outputs=raw_outputs,
        total_prompt_tokens=sum(r.prompt_tokens for r in responses),
        total_completion_tokens=sum(r.completion_tokens for r in responses),
        total_latency_s=round(sum(r.latency_s for r in responses), 4),
    )
