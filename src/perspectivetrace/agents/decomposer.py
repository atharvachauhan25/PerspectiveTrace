"""Decomposer node: extracts issue, actors, candidate axes, and per-partition sub-queries."""

from __future__ import annotations

import json
from typing import Any

from pydantic import ValidationError

from perspectivetrace.llm import LLMClient, LLMResponse, strip_think_tags
from perspectivetrace.schemas import Decomposition

DECOMPOSER_SYSTEM_PROMPT = """You are the Decomposer agent in PerspectiveTrace.
Given a contested policy or editorial query and the list of available corpus partitions, output valid JSON only with these exact keys:
{
  "issue": "<concise neutral summary of the underlying question>",
  "actors": ["<stakeholder or institutional group>", ...],
  "candidate_axes": ["<possible disagreement axis to check against evidence>", ...],
  "selected_partitions": ["<partition_id>", ...],
  "sub_queries": {"<partition_id>": "<focused retrieval search query for that partition>"}
}

Rules:
- Stay neutral in `issue`; never endorse either side.
- List 2-6 concrete `actors` and 2-4 `candidate_axes` phrased as questions or tensions to verify against retrieved evidence.
- `selected_partitions` MUST be a non-empty subset of the provided `available_partitions`. Normally include ALL available partitions so no viewpoint is silenced before retrieval.
- Provide one focused search query in `sub_queries` for EVERY selected partition.
- Output JSON only, with no markdown fences or extra commentary."""


def _default_partition_descriptions(partitions: list[str]) -> dict[str, str]:
    if set(partitions) == {"A", "B"}:
        return {
            "A": "Editorial arguing YES / supporting the question's proposition",
            "B": "Editorial arguing NO / opposing the question's proposition",
        }
    return {p: f"Corpus partition {p}" for p in partitions}


def _parse_and_validate_decomposition(
    raw_content: str,
    *,
    query: str,
    available_partitions: list[str],
) -> Decomposition:
    cleaned = strip_think_tags(raw_content)
    data: Any = json.loads(cleaned)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object from Decomposer, got {type(data).__name__}")
    data["query"] = query
    selected = data.get("selected_partitions") or []
    unknown = [p for p in selected if p not in set(available_partitions)]
    if unknown:
        raise ValueError(
            f"Decomposer selected unknown partitions {unknown}; allowed={available_partitions}"
        )
    return Decomposition.model_validate(data)


def decompose_query(
    query: str,
    available_partitions: list[str],
    llm: LLMClient,
    *,
    partition_descriptions: dict[str, str] | None = None,
    profile: str | None = None,
) -> tuple[Decomposition, LLMResponse]:
    """Decompose a policy query into actors, candidate axes, and per-partition sub-queries."""
    if not available_partitions:
        raise ValueError("available_partitions must be non-empty")

    descriptions = partition_descriptions or _default_partition_descriptions(available_partitions)
    partition_lines = "\n".join(
        f"- {pid}: {descriptions.get(pid, f'Corpus partition {pid}')}"
        for pid in available_partitions
    )
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": DECOMPOSER_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"Query: {query}\n\n"
                f"Available partitions (use exact IDs):\n{partition_lines}"
            ),
        },
    ]

    last_error: Exception | None = None
    for attempt in range(2):
        resp = llm.chat(messages, profile=profile, json_mode=True)
        try:
            decomp = _parse_and_validate_decomposition(
                resp.content,
                query=query,
                available_partitions=available_partitions,
            )
            return decomp, resp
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
                        f"Your previous JSON failed validation: {exc}. "
                        f"Fix it and return valid JSON only using partitions from {available_partitions}."
                    ),
                },
            ]

    raise ValueError(f"Decomposer failed schema validation after retry: {last_error}") from last_error
