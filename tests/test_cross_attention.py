"""Verification of FLAN-T5 Teacher-Forced Cross-Attention Extraction."""

from perspectivetrace.provenance.cross_attention import CrossAttentionAligner


def test_cross_attention_alignment():
    aligner = CrossAttentionAligner(use_mock=True)

    evidence = "Eliminating fuel subsidies will reduce federal debt expenditure by 1.8% annually."
    claim = "Removing the fuel subsidy is projected to reduce federal debt expenditure."

    result = aligner.extract_cross_attentions(evidence, claim)

    assert "attention_matrix" in result
    mat = result["attention_matrix"]
    assert len(mat.shape) == 2, "Attention matrix must be 2D (claim_len x evidence_len)"
    assert mat.shape[0] == len(result["claim_tokens"])
    assert mat.shape[1] == len(result["evidence_tokens"])

    coverage = aligner.compute_alignment_coverage(evidence, claim)
    assert coverage > 0.0, "Alignment coverage must be non-zero for overlapping semantics"


def test_cross_attention_boost_factor_and_boundaries():
    from perspectivetrace.provenance.cross_attention import ALIGNMENT_BOOST_FACTOR
    assert ALIGNMENT_BOOST_FACTOR == 1.5

    aligner = CrossAttentionAligner(use_mock=True)
    assert aligner.compute_alignment_coverage("", "") == 0.0
