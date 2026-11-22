"""LangGraph/ReAct agent nodes for PerspectiveTrace (Nikunj)."""

from __future__ import annotations

from perspectivetrace.agents.auditor import (
    audit_neutral_framing,
    audit_report,
    make_paraphrase_verifier,
    score_stance_conflict,
    split_claims,
    strip_inline_citations,
    trace_claims,
)
from perspectivetrace.agents.decomposer import DECOMPOSER_SYSTEM_PROMPT, decompose_query
from perspectivetrace.agents.graph import AgentState, build_pipeline_graph, run_pipeline
from perspectivetrace.agents.synthesizer import (
    FRONT_SYNTHESIS_SYSTEM_PROMPT,
    NEUTRAL_FRAMING_SYSTEM_PROMPT,
    SynthesisResult,
    synthesize_front,
    synthesize_neutral_framing,
    synthesize_report,
)

__all__ = [
    "AgentState",
    "DECOMPOSER_SYSTEM_PROMPT",
    "FRONT_SYNTHESIS_SYSTEM_PROMPT",
    "NEUTRAL_FRAMING_SYSTEM_PROMPT",
    "SynthesisResult",
    "audit_neutral_framing",
    "audit_report",
    "build_pipeline_graph",
    "decompose_query",
    "make_paraphrase_verifier",
    "run_pipeline",
    "score_stance_conflict",
    "split_claims",
    "strip_inline_citations",
    "synthesize_front",
    "synthesize_neutral_framing",
    "synthesize_report",
    "trace_claims",
]
