"""Frozen shared Pydantic contracts for PerspectiveTrace.

Implements both the October 20 reporting contract (documented reactions,
positions, optional source-proposed solutions, nullable consequences) and the
legacy Listing 1 dilemma-card JSON export from the project proposal.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator


class Document(BaseModel):
    """Normalized source article prior to passage chunking."""

    doc_id: str
    dataset: str
    topic_id: str
    title: str
    text: str
    url: str | None = None
    published_date: str | None = None
    author: str | None = None
    outlet: str | None = None
    content_hash: str
    issue_stance: str | None = None
    ideology_label: str | None = None
    outlet_bias_label: str | None = None
    label_provenance: str


class Passage(BaseModel):
    """Indexed passage chunk retaining exact half-open character offsets."""

    passage_id: str
    doc_id: str
    partition_id: str
    topic_id: str
    title: str
    text: str
    char_start: int
    char_end: int
    source: str
    outlet: str | None = None
    published_date: str | None = None

    @model_validator(mode="after")
    def _validate_offsets(self) -> Passage:
        if self.char_start < 0 or self.char_end < self.char_start:
            raise ValueError(
                f"Invalid passage offsets [{self.char_start}, {self.char_end}) for {self.passage_id}"
            )
        return self


Doc = Passage


class RetrievalHit(BaseModel):
    """Single ranked retrieval hit from a sparse, dense, or hybrid retriever."""

    passage: Passage
    score: float
    rank: int
    retriever: Literal["bm25", "dense", "hybrid"]


Hit = RetrievalHit


class RetrievalBundle(BaseModel):
    """All evidence retrieved for a query across active corpus partitions."""

    query: str
    corpus_version: str
    index_version: str
    k_per_partition: int
    token_budget: int
    actual_tokens: int = 0
    truncated: bool = False
    hits_by_partition: dict[str, list[RetrievalHit]] = Field(default_factory=dict)


class ProvenanceTrace(BaseModel):
    """Inference-time span or paraphrase grounding evidence for one claim span."""

    claim_span: str
    provenance_type: Literal["VERBATIM", "PARAPHRASE", "UNGROUNDED"]
    source_id: str | None = None
    source_title: str | None = None
    char_offset: tuple[int, int] | None = None
    claim_char_offset: tuple[int, int] | None = None
    ngram_len: int = 0
    cosine_sim: float | None = None
    nli_entailment_prob: float | None = None
    attention_coverage: float | None = None
    factoid_flags: list[str] = Field(default_factory=list)


SpanEvidence = ProvenanceTrace


class SCSDetail(BaseModel):
    """Stance Conflict Score breakdown adapted from TraceAlign BCI."""

    position_id: str
    assigned_partition: str
    own_partition_max: float | None = None
    own_winning_source_id: str | None = None
    competing_partition: str | None = None
    competing_partition_max: float | None = None
    competing_winning_source_id: str | None = None
    scs_nli: float | None = None
    scs_lexical: float | None = None
    status: Literal["positive", "review_attribution", "unavailable"]
    strict_gate_pass: bool | None = None


class DocumentedItem(BaseModel):
    """A single source-backed reaction, position, or source-proposed solution."""

    item_id: str
    statement: str
    speaker: str | None = None
    outlet: str | None = None
    published_date: str | None = None
    projected_consequence: str | None = None
    consequence_source_id: str | None = None
    provenance_trace: list[ProvenanceTrace] = Field(default_factory=list)
    scs: SCSDetail | None = None


class Front(BaseModel):
    """An evidence-backed perspective front containing documented reactions and optional proposals."""

    front_id: str
    partition_id: str
    stance_label: str
    reactions: list[DocumentedItem] = Field(default_factory=list)
    proposals: list[DocumentedItem] = Field(default_factory=list)
    proposal_status: Literal["proposals_found", "no_proposal_found_in_retrieved_evidence"] = (
        "no_proposal_found_in_retrieved_evidence"
    )

    @model_validator(mode="after")
    def _validate_proposal_status(self) -> Front:
        has_proposals = len(self.proposals) > 0
        if has_proposals and self.proposal_status != "proposals_found":
            raise ValueError(
                f"Front {self.front_id} has {len(self.proposals)} proposals but "
                f"proposal_status={self.proposal_status!r}"
            )
        if not has_proposals and self.proposal_status != "no_proposal_found_in_retrieved_evidence":
            raise ValueError(
                f"Front {self.front_id} has no proposals but proposal_status={self.proposal_status!r}"
            )
        return self


class PerspectiveReport(BaseModel):
    """Structured perspective report (20 Oct contract) with Listing 1 legacy export."""

    report_id: str
    query_topic: str
    neutral_framing: str
    fronts: list[Front] = Field(default_factory=list)
    coverage_status: Literal["full", "partial", "insufficient_evidence"] = "full"
    coverage_gaps: list[str] = Field(default_factory=list)
    framing_balance: float | None = None

    def to_legacy_dilemma_card(self) -> dict[str, Any]:
        """Export to Proposal Section 5 Listing 1 dilemma-card JSON structure.

        Preserves documented reactions/proposals without fabricating missing
        consequences or proposals.
        """
        options: list[dict[str, Any]] = []
        for idx, front in enumerate(self.fronts):
            primary_items = front.proposals if front.proposals else front.reactions
            if primary_items:
                statements = [item.statement.strip() for item in primary_items if item.statement.strip()]
                position_statement = " ".join(statements)
                consequences = [
                    item.projected_consequence.strip()
                    for item in primary_items
                    if item.projected_consequence and item.projected_consequence.strip()
                ]
                projected_consequence = " ".join(consequences) if consequences else None
                scs_scores = [item.scs.scs_nli for item in primary_items if item.scs and item.scs.scs_nli is not None]
                scs_value = min(scs_scores) if scs_scores else None
                traces = [
                    _trace_to_legacy(trace)
                    for item in primary_items
                    for trace in item.provenance_trace
                ]
            else:
                position_statement = "No documented reaction or proposal found in retrieved evidence."
                projected_consequence = None
                scs_value = None
                traces = []

            options.append(
                {
                    "option_id": f"OPT-{chr(65 + idx)}" if idx < 26 else f"OPT-{idx + 1}",
                    "stance_label": front.stance_label,
                    "position_statement": position_statement,
                    "projected_consequence": projected_consequence,
                    "stance_conflict_score": scs_value,
                    "proposal_status": front.proposal_status,
                    "provenance_trace": traces,
                }
            )

        return {
            "dilemma_id": self.report_id,
            "query_topic": self.query_topic,
            "neutral_framing": self.neutral_framing,
            "coverage_status": self.coverage_status,
            "coverage_gaps": list(self.coverage_gaps),
            "options": options,
        }


def _trace_to_legacy(trace: ProvenanceTrace) -> dict[str, Any]:
    """Serialize one ProvenanceTrace using Proposal Listing 1 key names."""
    entry: dict[str, Any] = {
        "claim_span": trace.claim_span,
        "provenance_type": trace.provenance_type,
        "source_id": trace.source_id,
        "source_title": trace.source_title,
    }
    if trace.char_offset is not None:
        entry["char_offset"] = list(trace.char_offset)
    if trace.nli_entailment_prob is not None:
        entry["nli_entailment_prob"] = trace.nli_entailment_prob
    if trace.cosine_sim is not None:
        entry["cosine_sim"] = trace.cosine_sim
    if trace.attention_coverage is not None:
        entry["attention_coverage"] = trace.attention_coverage
    return entry


class FramingAudit(BaseModel):
    """Bidirectional NLI check on neutral framing against active partitions."""

    entailment_by_partition: dict[str, float] = Field(default_factory=dict)
    contradiction_by_partition: dict[str, float] = Field(default_factory=dict)
    framing_balance: float | None = None
    passed: bool = True
    notes: list[str] = Field(default_factory=list)


class AuditReport(BaseModel):
    """Complete provenance, SCS, and framing audit outcome for one candidate draft."""

    attempt: int
    provenance_traces: list[ProvenanceTrace] = Field(default_factory=list)
    scs_details: list[SCSDetail] = Field(default_factory=list)
    framing_audit: FramingAudit | None = None
    ungrounded_claims: list[str] = Field(default_factory=list)
    rejection_reasons: list[str] = Field(default_factory=list)
    approved: bool


class AttemptRecord(BaseModel):
    """Single synthesis draft and its corresponding audit result."""

    attempt_number: int
    candidate_report: PerspectiveReport | None = None
    raw_output: str = ""
    audit_report: AuditReport | None = None
    latency_s: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0


class RunRecord(BaseModel):
    """Immutable per-query experiment log record preserving all failed/rejected attempts."""

    run_id: str
    system_id: str
    query_id: str
    query_text: str
    repeat_idx: int = 0
    timestamp_utc: str
    git_commit: str
    config_hash: str
    corpus_version: str
    index_version: str
    generator_model: str
    decoding_params: dict[str, Any] = Field(default_factory=dict)
    retrieval_bundle: RetrievalBundle | None = None
    attempts: list[AttemptRecord] = Field(default_factory=list)
    final_report: PerspectiveReport | None = None
    status: Literal["approved", "failed_audit", "insufficient_evidence", "error"]
    total_latency_s: float = 0.0
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    is_fixture: bool = False
    error_message: str | None = None

    @model_validator(mode="after")
    def _validate_final_status_consistency(self) -> RunRecord:
        if self.status != "approved" and self.final_report is not None:
            raise ValueError(
                f"Run {self.run_id} has status={self.status!r}; "
                "a non-approved run must keep final_report=None and store drafts in attempts."
            )
        if self.status == "approved" and self.final_report is None:
            raise ValueError(f"Run {self.run_id} has status='approved' but final_report is None.")
        return self


class Decomposition(BaseModel):
    """Structured query decomposition produced by the Decomposer node."""

    query: str
    issue: str
    actors: list[str] = Field(default_factory=list)
    candidate_axes: list[str] = Field(default_factory=list)
    selected_partitions: list[str] = Field(default_factory=list)
    sub_queries: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_partitions_and_subqueries(self) -> Decomposition:
        if not self.selected_partitions:
            raise ValueError("Decomposition must select at least one partition.")
        for pid in self.selected_partitions:
            sub_q = self.sub_queries.get(pid, "")
            if not isinstance(sub_q, str) or not sub_q.strip():
                raise ValueError(
                    f"Decomposition selected partition {pid!r} but sub_queries[{pid!r}] is missing or empty."
                )
        return self

