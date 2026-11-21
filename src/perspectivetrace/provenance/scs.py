"""Stance Conflict Score (SCS) Engine (TraceAlign BCI Adaptation).

Implements Stage 4 of PerspectiveTrace:
1. Semantic SCS via DeBERTa-v3-large cross-encoder (Proposal Eq. 2–3).
2. Diagnostic vs Strict Gate (Ablation A3) mode.
3. Lexical SCS (Extra E1) adapting TraceAlign's BCI using a Dirichlet-smoothed
   Query-Likelihood Language Model (CS F469 Chapter 12).
4. Neutral Framing Balance Verification (|phi_A - phi_B|).

References:
- TraceAlign (Das, Jain, Chadha, 2025): Belief Conflict Index (BCI)
- PerspectiveTrace Formal Proposal §4.4
"""

from __future__ import annotations
import math
from collections import Counter
from dataclasses import dataclass
from typing import List, Dict, Optional, Any

from perspectivetrace.schemas import Passage, SCSDetail, FramingAudit


@dataclass
class SCSResult:
    """Result of Stance Conflict Scoring for a single option."""
    option_id: str
    target_stance: str
    scs_score: float                     # Semantic SCS (Eq. 2)
    own_entailment: float                # phi_NLI(o_i, D(C_i))
    competing_max_entailment: float      # max_{j != i} phi_NLI(o_i, D(C_j))
    competing_winning_stance: Optional[str]
    best_own_doc_id: Optional[str]
    best_competing_doc_id: Optional[str]
    diagnostic_status: str               # "PASS" (SCS > 0), "REVIEW" (SCS <= 0), or "UNAVAILABLE"
    lexical_scs: Optional[float] = None  # Extra E1 BCI form

    def to_schema_detail(self, strict_gate: bool = False) -> SCSDetail:
        if self.diagnostic_status == "UNAVAILABLE" or (self.best_own_doc_id is None and self.own_entailment <= 0.0):
            status_lit = "unavailable"
        elif self.scs_score > 0:
            status_lit = "positive"
        else:
            status_lit = "review_attribution"

        return SCSDetail(
            position_id=self.option_id,
            assigned_partition=self.target_stance,
            own_partition_max=round(self.own_entailment, 4) if self.best_own_doc_id is not None else None,
            own_winning_source_id=self.best_own_doc_id,
            competing_partition=self.competing_winning_stance,
            competing_partition_max=round(self.competing_max_entailment, 4) if self.best_competing_doc_id is not None else None,
            competing_winning_source_id=self.best_competing_doc_id,
            scs_nli=round(self.scs_score, 4) if status_lit != "unavailable" else None,
            scs_lexical=round(self.lexical_scs, 4) if self.lexical_scs is not None else None,
            status=status_lit,
            strict_gate_pass=(bool(self.scs_score > 0) if status_lit != "unavailable" else False) if strict_gate else None
        )


@dataclass
class FramingBalanceResult:
    """Result of neutral framing verification across opposing stances."""
    framing_text: str
    phi_a: float
    phi_b: float
    balance_delta: float
    is_balanced: bool


def compute_scs(
    option_id: str,
    target_stance: str,
    option_statement: str,
    own_partition_docs: List[Passage],
    competing_partitions_docs: Dict[str, List[Passage]],
    nli_scorer: Any,
    diagnostic_threshold: float = 0.0
) -> SCSResult:
    """Computes the Semantic Stance Conflict Score (Eq. 2-3).

    phi_NLI(o, D) = max_{d in D} P(Entailment | Premise=d, Hypothesis=o)
    SCS(o_i) = phi_NLI(o_i, D(C_i)) - max_{j != i} phi_NLI(o_i, D(C_j))
    """
    if not own_partition_docs:
        return SCSResult(
            option_id=option_id,
            target_stance=target_stance,
            scs_score=0.0,
            own_entailment=0.0,
            competing_max_entailment=0.0,
            competing_winning_stance=None,
            best_own_doc_id=None,
            best_competing_doc_id=None,
            diagnostic_status="UNAVAILABLE",
            lexical_scs=None
        )

    own_best_prob = -1.0
    own_best_doc_id = None
    for doc in own_partition_docs:
        prob = nli_scorer.predict_entailment(premise=doc.text, hypothesis=option_statement)
        if prob > own_best_prob:
            own_best_prob = prob
            own_best_doc_id = getattr(doc, "passage_id", getattr(doc, "doc_id", "DOC"))

    competing_max_prob = 0.0
    competing_winning_stance = None
    competing_winning_doc_id = None

    if competing_partitions_docs:
        for stance, docs in competing_partitions_docs.items():
            for doc in docs:
                prob = nli_scorer.predict_entailment(premise=doc.text, hypothesis=option_statement)
                if prob > competing_max_prob:
                    competing_max_prob = prob
                    competing_winning_stance = stance
                    competing_winning_doc_id = getattr(doc, "passage_id", getattr(doc, "doc_id", "DOC"))

    scs_value = own_best_prob - competing_max_prob
    diagnostic_status = "PASS" if scs_value > diagnostic_threshold else "REVIEW"

    return SCSResult(
        option_id=option_id,
        target_stance=target_stance,
        scs_score=scs_value,
        own_entailment=own_best_prob,
        competing_max_entailment=competing_max_prob,
        competing_winning_stance=competing_winning_stance,
        best_own_doc_id=own_best_doc_id,
        best_competing_doc_id=competing_winning_doc_id,
        diagnostic_status=diagnostic_status
    )


def compute_lexical_scs(
    span_tokens: List[str],
    target_stance: str,
    partition_token_counts: Dict[str, Counter[str]],
    background_token_counts: Counter[str],
    mu: float = 1000.0
) -> float:
    """Computes Lexical SCS in BCI form (Extra E1)."""
    if not span_tokens:
        return 0.0

    total_bg_tokens = sum(background_token_counts.values()) or 1
    own_counts = partition_token_counts.get(target_stance, Counter())
    own_len = sum(own_counts.values())

    log_ratio_sum = 0.0

    for token in span_tokens:
        tok = token.lower()
        p_bg = (background_token_counts[tok] + 1e-6) / total_bg_tokens
        p_own = (own_counts[tok] + mu * p_bg) / (own_len + mu)

        max_competing_p = 1e-12
        for comp_stance, comp_counts in partition_token_counts.items():
            if comp_stance == target_stance:
                continue
            comp_len = sum(comp_counts.values())
            p_comp = (comp_counts[tok] + mu * p_bg) / (comp_len + mu)
            if p_comp > max_competing_p:
                max_competing_p = p_comp

        log_ratio = math.log(max(p_own, 1e-12) / max_competing_p)
        log_ratio_sum += log_ratio

    return log_ratio_sum / len(span_tokens)


def check_neutral_framing(
    framing_text: str,
    partition_a_docs: List[Passage],
    partition_b_docs: List[Passage],
    nli_scorer: Any,
    tolerance: float = 0.25
) -> FramingBalanceResult:
    """Evaluates neutral framing balance (|phi_A - phi_B|) via bidirectional NLI."""
    phi_a = max(
        (nli_scorer.predict_entailment(d.text, framing_text) for d in partition_a_docs),
        default=0.0
    )
    phi_b = max(
        (nli_scorer.predict_entailment(d.text, framing_text) for d in partition_b_docs),
        default=0.0
    )

    delta = abs(phi_a - phi_b)
    is_balanced = delta <= tolerance

    return FramingBalanceResult(
        framing_text=framing_text,
        phi_a=phi_a,
        phi_b=phi_b,
        balance_delta=delta,
        is_balanced=is_balanced
    )
