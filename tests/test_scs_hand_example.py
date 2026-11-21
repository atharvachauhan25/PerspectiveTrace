"""Hand-computed reference verification for Stance Conflict Scoring (SCS).

Tests Proposal Equations 2 and 3:
  phi_NLI(o, D) = max_{d in D} P(Entailment | Premise=d, Hypothesis=o)
  SCS(o_i) = phi_NLI(o_i, D(C_i)) - max_{j != i} phi_NLI(o_i, D(C_j))
"""

from collections import Counter
from perspectivetrace.schemas import Passage
from perspectivetrace.provenance.scs import compute_scs, compute_lexical_scs, check_neutral_framing


class MockNLIScorer:
    def predict_entailment(self, premise: str, hypothesis: str) -> float:
        p_lower = premise.lower()
        h_lower = hypothesis.lower()
        overlap = len(set(p_lower.split()) & set(h_lower.split()))
        total_h = len(set(h_lower.split())) or 1
        return round(min(1.0, max(0.05, overlap / total_h)), 3)


def test_hand_computed_scs_pass_and_bleed():
    p_right = Passage(
        passage_id="PASS-RIGHT-104",
        doc_id="DOC-RIGHT-104",
        partition_id="Right",
        topic_id="fuel-subsidies",
        title="Fiscal Review",
        text="Eliminate fuel subsidies immediately to curb public deficit expansion and redirect capital toward market-driven investments.",
        char_start=0,
        char_end=128,
        source="MultiOpEd"
    )
    p_left = Passage(
        passage_id="PASS-LEFT-089",
        doc_id="DOC-LEFT-089",
        partition_id="Left",
        topic_id="fuel-subsidies",
        title="Labor Watch",
        text="Maintain targeted fuel price caps for agricultural freight and smallholder transport operators to protect low-income households.",
        char_start=0,
        char_end=130,
        source="MultiOpEd"
    )

    nli_scorer = MockNLIScorer()

    # Case 1: Option A authentically advocates Right stance
    option_a_text = "Eliminate fuel subsidies immediately to curb public deficit expansion and redirect capital."
    res_a = compute_scs(
        option_id="OPT-A",
        target_stance="Right",
        option_statement=option_a_text,
        own_partition_docs=[p_right],
        competing_partitions_docs={"Left": [p_left]},
        nli_scorer=nli_scorer
    )

    assert res_a.scs_score > 0.0, "Authentic stance option must have SCS > 0"
    assert res_a.diagnostic_status == "PASS"

    # Verify to_schema_detail converts to Nikunj's SCSDetail schema
    detail = res_a.to_schema_detail(strict_gate=True)
    assert detail.status == "positive"
    assert detail.strict_gate_pass is True

    # Case 2: Option exhibiting stance bleed
    option_bleed_text = "Maintain targeted fuel price caps for smallholder transport operators."
    res_bleed = compute_scs(
        option_id="OPT-BLEED",
        target_stance="Right",
        option_statement=option_bleed_text,
        own_partition_docs=[p_right],
        competing_partitions_docs={"Left": [p_left]},
        nli_scorer=nli_scorer
    )

    assert res_bleed.scs_score <= 0.0, "Stance bleed option must have SCS <= 0"
    assert res_bleed.diagnostic_status == "REVIEW"
    bleed_detail = res_bleed.to_schema_detail(strict_gate=True)
    assert bleed_detail.status == "review_attribution"
    assert bleed_detail.strict_gate_pass is False


def test_scs_empty_partition_returns_unavailable():
    nli_scorer = MockNLIScorer()
    p_comp = Passage(
        passage_id="PASS-LEFT-089",
        doc_id="DOC-LEFT-089",
        partition_id="Left",
        topic_id="fuel-subsidies",
        title="Labor Watch",
        text="Maintain targeted fuel price caps.",
        char_start=0,
        char_end=35,
        source="MultiOpEd"
    )
    res_empty = compute_scs(
        option_id="OPT-NO-DOCS",
        target_stance="Right",
        option_statement="Eliminate subsidies.",
        own_partition_docs=[],
        competing_partitions_docs={"Left": [p_comp]},
        nli_scorer=nli_scorer
    )
    assert res_empty.diagnostic_status == "UNAVAILABLE"
    detail = res_empty.to_schema_detail(strict_gate=False)
    assert detail.status == "unavailable"
    assert detail.strict_gate_pass is None
    assert detail.own_partition_max is None


def test_to_schema_detail_diagnostic_vs_strict_gate():
    p_right = Passage(
        passage_id="PASS-RIGHT-104",
        doc_id="DOC-RIGHT-104",
        partition_id="Right",
        topic_id="fuel-subsidies",
        title="Fiscal Review",
        text="Eliminate fuel subsidies immediately to curb public deficit expansion.",
        char_start=0,
        char_end=72,
        source="MultiOpEd"
    )
    nli_scorer = MockNLIScorer()
    res = compute_scs(
        option_id="OPT-A",
        target_stance="Right",
        option_statement="Eliminate fuel subsidies immediately.",
        own_partition_docs=[p_right],
        competing_partitions_docs={},
        nli_scorer=nli_scorer
    )
    # Diagnostic mode: strict_gate_pass is None
    diag_detail = res.to_schema_detail(strict_gate=False)
    assert diag_detail.strict_gate_pass is None
    assert diag_detail.status == "positive"

    # Strict gate mode (Ablation A3): strict_gate_pass is True/False
    strict_detail = res.to_schema_detail(strict_gate=True)
    assert strict_detail.strict_gate_pass is True


def test_lexical_scs_bci_form():
    right_corpus = Counter("eliminate fuel subsidies curb deficit market investments capital deficit deficit".split())
    left_corpus = Counter("maintain fuel price caps agricultural freight protect low-income households".split())
    bg_corpus = right_corpus + left_corpus

    span_right = ["curb", "deficit", "investments"]
    span_left = ["price", "caps", "protect"]

    lex_scs_right = compute_lexical_scs(
        span_tokens=span_right,
        target_stance="Right",
        partition_token_counts={"Right": right_corpus, "Left": left_corpus},
        background_token_counts=bg_corpus,
        mu=100.0
    )
    lex_scs_bleed = compute_lexical_scs(
        span_tokens=span_left,
        target_stance="Right",
        partition_token_counts={"Right": right_corpus, "Left": left_corpus},
        background_token_counts=bg_corpus,
        mu=100.0
    )

    assert lex_scs_right > 0.0, "Lexical SCS must be positive for own-stance terms"
    assert lex_scs_bleed < 0.0, "Lexical SCS must be negative for competing-stance terms"


def test_neutral_framing_check():
    p_a = Passage(
        passage_id="P1",
        doc_id="D1",
        partition_id="A",
        topic_id="T1",
        title="Title A",
        text="Fuel subsidies strain the national treasury and increase sovereign debt.",
        char_start=0,
        char_end=78,
        source="Test"
    )
    p_b = Passage(
        passage_id="P2",
        doc_id="D2",
        partition_id="B",
        topic_id="T1",
        title="Title B",
        text="Subsidies protect consumers from sudden energy and transport price spikes.",
        char_start=0,
        char_end=77,
        source="Test"
    )

    class FramingNLIScorer:
        def predict_entailment(self, premise: str, hypothesis: str) -> float:
            return 0.70

    framing = "Legislators are debating whether to terminate fuel subsidies, balancing fiscal stability against public price shocks."
    res = check_neutral_framing(
        framing_text=framing,
        partition_a_docs=[p_a],
        partition_b_docs=[p_b],
        nli_scorer=FramingNLIScorer(),
        tolerance=0.20
    )

    assert res.is_balanced is True
    assert res.balance_delta == 0.0
