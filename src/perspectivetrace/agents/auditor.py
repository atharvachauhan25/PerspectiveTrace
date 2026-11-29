"""Auditor node: exact suffix-array + paraphrase tracing, SCS, and neutral-framing audit."""

from __future__ import annotations

import re
from collections import Counter
from typing import Any, Callable

import numpy as np

from perspectivetrace.provenance.scs import check_neutral_framing, compute_lexical_scs, compute_scs
from perspectivetrace.provenance.suffix_array import SuffixArrayProvenanceIndex
from perspectivetrace.schemas import (
    AuditReport,
    DocumentedItem,
    FramingAudit,
    Passage,
    PerspectiveReport,
    ProvenanceTrace,
    RetrievalBundle,
    SCSDetail,
)

_CITE_BRACKET_RE = re.compile(r"\s*\[([^\[\]]+)\]")
_ID_SHAPED_RE = re.compile(r"^(?=.*[A-Za-z])(?=.*\d)[A-Za-z0-9_.:-]+$|^[A-Z0-9]+(?:[-_][A-Z0-9]+)+$")
_ABBREV_RE = re.compile(
    r"(?i)(?:\b(?:gov|sen|rep|pres|dr|mr|mrs|ms|prof|st|jr|sr|inc|ltd|corp|co|no|nos|vs|v|etc|fig|vol|jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec|u\.s|u\.k|d\.c|e\.g|i\.e)\.|(?:\b[a-z]\.))\s*$"
)
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_WORD_RE = re.compile(r"\w+")


def strip_inline_citations(text: str, known_ids: set[str] | None = None) -> str:
    """Remove inline [passage_id] markers while preserving editorial brackets like [it]."""
    def _repl(match: re.Match[str]) -> str:
        tok = match.group(1).strip()
        if (known_ids and tok in known_ids) or _ID_SHAPED_RE.match(tok):
            return ""
        return match.group(0)

    return _CITE_BRACKET_RE.sub(_repl, text).strip()


def split_claims(text: str, known_ids: set[str] | None = None) -> list[str]:
    """Split a statement into individual non-empty claim sentences without splitting abbreviations."""
    cleaned = strip_inline_citations(text, known_ids=known_ids)
    if not cleaned:
        return []
    raw_parts = [s.strip() for s in _SENT_SPLIT_RE.split(cleaned) if s.strip()]
    merged: list[str] = []
    for part in raw_parts:
        if merged and _ABBREV_RE.search(merged[-1]):
            merged[-1] = f"{merged[-1]} {part}"
        else:
            merged.append(part)
    return merged


def _split_sentences_with_offsets(text: str) -> list[tuple[str, int, int]]:
    """Split passage text into sentence chunks while preserving [start, end) char offsets."""
    spans: list[tuple[str, int, int]] = []
    start = 0
    for match in re.finditer(r"[.!?]+(?:\s+|$)", text):
        end = match.start() + len(match.group(0).rstrip())
        snippet = text[start:end].strip()
        if snippet:
            lead_trim = text.find(snippet, start, end)
            spans.append((snippet, lead_trim, lead_trim + len(snippet)))
        start = match.end()
    tail = text[start:].strip()
    if tail:
        lead_trim = text.find(tail, start)
        spans.append((tail, lead_trim, lead_trim + len(tail)))
    return spans or [(text, 0, len(text))]


def make_paraphrase_verifier(
    encoder: Any,
    nli_scorer: Any,
    *,
    cos_threshold: float = 0.82,
    nli_threshold: float = 0.50,
) -> Callable[[str, list[Passage]], ProvenanceTrace | None]:
    """Build a dense-cosine + DeBERTa NLI paraphrase verifier over same-partition passages."""

    def _verify(claim: str, own_passages: list[Passage]) -> ProvenanceTrace | None:
        if not own_passages:
            return None
        candidates: list[tuple[Passage, str, int, int]] = []
        for p in own_passages:
            for sent, s_start, s_end in _split_sentences_with_offsets(p.text):
                candidates.append((p, sent, s_start, s_end))
        if not candidates:
            return None

        texts = [claim, *(c[1] for c in candidates)]
        vecs = encoder.encode_passages(texts)
        q_vec = vecs[0]
        c_vecs = vecs[1:]
        sims = c_vecs @ q_vec

        ranked_idx = np.argsort(-sims)
        best_cos = float(sims[int(ranked_idx[0])])
        if best_cos <= cos_threshold:
            return None

        for idx in ranked_idx:
            cos_val = float(sims[int(idx)])
            if cos_val <= cos_threshold:
                break
            passage, sent_text, s_start, s_end = candidates[int(idx)]
            entail_prob = float(nli_scorer.predict_entailment(premise=sent_text, hypothesis=claim))
            if entail_prob >= nli_threshold:
                return ProvenanceTrace(
                    claim_span=claim,
                    provenance_type="PARAPHRASE",
                    source_id=passage.passage_id,
                    source_title=passage.title,
                    char_offset=(s_start, s_end),
                    ngram_len=0,
                    cosine_sim=round(cos_val, 4),
                    nli_entailment_prob=round(entail_prob, 4),
                )
        return None

    return _verify


def trace_claims(
    report: PerspectiveReport,
    bundle: RetrievalBundle,
    *,
    min_ngram: int = 6,
    paraphrase_fn: Callable[[str, list[Passage]], ProvenanceTrace | None] | None = None,
) -> tuple[PerspectiveReport, list[ProvenanceTrace], list[str], dict[str, list[str]]]:
    """Trace every sentence in every Front item against retrieved passages."""
    updated = report.model_copy(deep=True)
    passages_by_part: dict[str, list[Passage]] = {
        part: [hit.passage for hit in hits]
        for part, hits in bundle.hits_by_partition.items()
        if hits
    }
    known_ids = {p.passage_id for ps in passages_by_part.values() for p in ps}
    all_passages = [p for ps in passages_by_part.values() for p in ps]
    known_ids = {p.passage_id for p in all_passages}
    sa_index = SuffixArrayProvenanceIndex(all_passages, min_ngram=min_ngram)

    all_traces: list[ProvenanceTrace] = []
    ungrounded_claims: list[str] = []
    feedback_by_partition: dict[str, list[str]] = {}

    for front in updated.fronts:
        own_passages = passages_by_part.get(front.partition_id, [])
        items: list[DocumentedItem] = [*front.reactions, *front.proposals]
        for item in items:
            claim_texts = split_claims(item.statement, known_ids=known_ids)
            if item.projected_consequence:
                claim_texts.extend(split_claims(item.projected_consequence, known_ids=known_ids))

            item_traces: list[ProvenanceTrace] = []
            for claim in claim_texts:
                trace = sa_index.evaluate_claim_provenance(claim, target_partition=front.partition_id)
                if trace.provenance_type == "UNGROUNDED" and paraphrase_fn is not None:
                    para_trace = paraphrase_fn(claim, own_passages)
                    if para_trace is not None:
                        trace = para_trace
                item_traces.append(trace)
                all_traces.append(trace)
                if trace.provenance_type == "UNGROUNDED":
                    ungrounded_claims.append(claim)
                    feedback_by_partition.setdefault(front.partition_id, []).append(
                        f"Ungrounded claim in {item.item_id} (no >={min_ngram}-token verbatim match "
                        f"or qualifying paraphrase in partition {front.partition_id}): {claim!r}"
                    )
            item.provenance_trace = item_traces

    return updated, all_traces, ungrounded_claims, feedback_by_partition


def score_stance_conflict(
    report: PerspectiveReport,
    bundle: RetrievalBundle,
    nli_scorer: Any,
    *,
    strict_gate: bool = False,
    compute_lexical: bool = True,
) -> tuple[PerspectiveReport, list[SCSDetail], list[str], dict[str, list[str]]]:
    """Compute NLI-based SCS (and optional lexical SCS) for each documented item."""
    updated = report.model_copy(deep=True)
    passages_by_part: dict[str, list[Passage]] = {
        part: [hit.passage for hit in hits]
        for part, hits in bundle.hits_by_partition.items()
        if hits
    }
    known_ids = {p.passage_id for ps in passages_by_part.values() for p in ps}

    part_token_counts: dict[str, Counter[str]] = {}
    bg_counts: Counter[str] = Counter()
    if compute_lexical:
        for part, ps in passages_by_part.items():
            cnt: Counter[str] = Counter()
            for p in ps:
                cnt.update(_WORD_RE.findall(p.text.lower()))
            part_token_counts[part] = cnt
            bg_counts.update(cnt)

    scs_details: list[SCSDetail] = []
    strict_failures: list[str] = []
    feedback_by_partition: dict[str, list[str]] = {}

    for front in updated.fronts:
        own_docs = passages_by_part.get(front.partition_id, [])
        competing_docs = {
            part: ps
            for part, ps in passages_by_part.items()
            if part != front.partition_id and ps
        }
        for item in [*front.reactions, *front.proposals]:
            if not own_docs or not competing_docs:
                detail = SCSDetail(
                    position_id=item.item_id,
                    assigned_partition=front.partition_id,
                    status="unavailable",
                    scs_nli=None,
                    scs_lexical=None,
                    strict_gate_pass=None,
                )
            else:
                clean_stmt = strip_inline_citations(item.statement, known_ids=known_ids)
                if item.projected_consequence:
                    clean_stmt = (
                        f"{clean_stmt} {strip_inline_citations(item.projected_consequence, known_ids=known_ids)}"
                    ).strip()
                scs_res = compute_scs(
                    item.item_id,
                    front.partition_id,
                    clean_stmt,
                    own_docs,
                    competing_docs,
                    nli_scorer,
                )
                if compute_lexical and len(part_token_counts) >= 2:
                    span_toks = _WORD_RE.findall(clean_stmt.lower())
                    scs_res.lexical_scs = compute_lexical_scs(
                        span_toks,
                        front.partition_id,
                        part_token_counts,
                        bg_counts,
                    )
                # Populate strict_gate_pass on every item so both diagnostic & strict decisions are recorded.
                detail = scs_res.to_schema_detail(strict_gate=True)
                if strict_gate and detail.strict_gate_pass is False:
                    reason = (
                        f"Strict SCS gate rejected {item.item_id} in partition {front.partition_id} "
                        f"(scs_nli={detail.scs_nli}, own={detail.own_partition_max}, "
                        f"competing={detail.competing_partition_max})."
                    )
                    strict_failures.append(reason)
                    feedback_by_partition.setdefault(front.partition_id, []).append(reason)
            item.scs = detail
            scs_details.append(detail)

    return updated, scs_details, strict_failures, feedback_by_partition


def audit_neutral_framing(
    report: PerspectiveReport,
    bundle: RetrievalBundle,
    nli_scorer: Any,
    *,
    tolerance: float = 0.25,
) -> FramingAudit:
    """Run bidirectional NLI framing balance audit across active partitions."""
    passages_by_part: dict[str, list[Passage]] = {
        part: [hit.passage for hit in hits]
        for part, hits in bundle.hits_by_partition.items()
        if hits
    }
    known_ids = {p.passage_id for ps in passages_by_part.values() for p in ps}
    if len(passages_by_part) < 2:
        entail = {
            part: round(
                max((nli_scorer.predict_entailment(p.text, report.neutral_framing) for p in ps), default=0.0),
                4,
            )
            for part, ps in passages_by_part.items()
        }
        return FramingAudit(
            entailment_by_partition=entail,
            contradiction_by_partition={},
            framing_balance=None,
            passed=True,
            notes=["Fewer than two non-empty partitions; framing balance marked unavailable."],
        )

    part_keys = sorted(passages_by_part)
    if part_keys == ["A", "B"]:
        fb = check_neutral_framing(
            report.neutral_framing,
            passages_by_part["A"],
            passages_by_part["B"],
            nli_scorer,
            tolerance=tolerance,
        )
        entail = {"A": round(fb.phi_a, 4), "B": round(fb.phi_b, 4)}
        delta = round(fb.balance_delta, 4)
        passed = fb.is_balanced
    else:
        entail = {
            part: round(
                max((nli_scorer.predict_entailment(p.text, report.neutral_framing) for p in ps), default=0.0),
                4,
            )
            for part, ps in passages_by_part.items()
        }
        vals = list(entail.values())
        delta = round(max(vals) - min(vals), 4)
        passed = delta <= tolerance

    notes = [] if passed else [f"Framing entailment delta {delta} exceeds tolerance {tolerance}."]
    return FramingAudit(
        entailment_by_partition=entail,
        contradiction_by_partition={},
        framing_balance=delta,
        passed=passed,
        notes=notes,
    )


def audit_report(
    report: PerspectiveReport,
    bundle: RetrievalBundle,
    nli_scorer: Any,
    *,
    attempt: int = 1,
    min_ngram: int = 6,
    enforce_provenance: bool = True,
    strict_scs_gate: bool = False,
    framing_tolerance: float = 0.25,
    paraphrase_fn: Callable[[str, list[Passage]], ProvenanceTrace | None] | None = None,
) -> tuple[PerspectiveReport, AuditReport, dict[str, list[str]]]:
    """Run complete Stage 3-5 provenance, SCS, and neutral-framing audit."""
    traced_report, traces, ungrounded, prov_feedback = trace_claims(
        report,
        bundle,
        min_ngram=min_ngram,
        paraphrase_fn=paraphrase_fn,
    )
    scs_report, scs_details, strict_failures, scs_feedback = score_stance_conflict(
        traced_report,
        bundle,
        nli_scorer,
        strict_gate=strict_scs_gate,
    )
    framing_audit = audit_neutral_framing(
        scs_report,
        bundle,
        nli_scorer,
        tolerance=framing_tolerance,
    )
    scs_report.framing_balance = framing_audit.framing_balance

    rejection_reasons: list[str] = []
    if scs_report.coverage_status == "insufficient_evidence" or not scs_report.fronts:
        rejection_reasons.append("No documented fronts could be synthesized from retrieved evidence.")
    if enforce_provenance and ungrounded:
        rejection_reasons.append(f"{len(ungrounded)} claim(s) failed provenance verification.")
    if strict_scs_gate and strict_failures:
        rejection_reasons.extend(strict_failures)

    merged_feedback: dict[str, list[str]] = {}
    if enforce_provenance:
        for pid, msgs in prov_feedback.items():
            merged_feedback.setdefault(pid, []).extend(msgs)
    if strict_scs_gate:
        for pid, msgs in scs_feedback.items():
            merged_feedback.setdefault(pid, []).extend(msgs)

    audit = AuditReport(
        attempt=attempt,
        provenance_traces=traces,
        scs_details=scs_details,
        framing_audit=framing_audit,
        ungrounded_claims=ungrounded,
        rejection_reasons=rejection_reasons,
        approved=len(rejection_reasons) == 0,
    )
    return scs_report, audit, merged_feedback
