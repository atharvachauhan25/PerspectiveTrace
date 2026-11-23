"""Unit tests for Stage 3 ParaphraseVerifier and Paraphrase Grounding."""

import pytest
from perspectivetrace.schemas import Passage, ProvenanceTrace
from perspectivetrace.provenance.paraphrase import (
    ParaphraseVerifier,
    MockDenseEncoder,
    split_sentences_with_offsets,
    detect_factoid_mismatch,
)
from perspectivetrace.provenance.cross_attention import CrossAttentionAligner
from perspectivetrace.provenance.nli import DeBERTaNLIScorer


def test_sentence_splitting_with_offsets():
    text = "Fuel subsidies strain the national budget. They also increase sovereign debt expenditure! Will they be phased out?"
    sentences = split_sentences_with_offsets(text)
    assert len(sentences) == 3
    for s_text, start_c, end_c in sentences:
        assert text[start_c:end_c] == s_text
        assert len(s_text) > 0


def test_paraphrase_verifier_verbatim_precedence():
    p = Passage(
        passage_id="PASS-P01",
        doc_id="DOC-D01",
        partition_id="Right",
        topic_id="fuel-subsidies",
        title="Fiscal Review",
        text="Eliminating fuel subsidies will reduce federal debt expenditure by 1.8% annually across five years.",
        char_start=0,
        char_end=99,
        source="MultiOpEd"
    )
    verifier = ParaphraseVerifier()
    claim_verbatim = "Eliminating fuel subsidies will reduce federal debt expenditure by 1.8% annually across five years."
    trace = verifier.verify_claim(claim_verbatim, passages=[p], target_partition="Right")

    assert trace.provenance_type == "VERBATIM"
    assert trace.source_id == "PASS-P01"
    assert trace.ngram_len >= 6
    assert trace.cosine_sim == 1.0
    assert trace.nli_entailment_prob == 1.0
    assert trace.attention_coverage == 1.0


def test_paraphrase_verifier_paraphrase_promotion():
    p = Passage(
        passage_id="PASS-P02",
        doc_id="DOC-D02",
        partition_id="Right",
        topic_id="fuel-subsidies",
        title="Fiscal Realities",
        text="Eliminating fuel subsidies will reduce federal debt expenditure by 1.8% annually across five years.",
        char_start=0,
        char_end=99,
        source="MultiOpEd"
    )
    verifier = ParaphraseVerifier(
        cos_threshold=0.80,
        nli_threshold=0.50,
        coverage_threshold=0.30
    )
    # Paraphrase using synonyms (ending/cut/deficit)
    claim_para = "Ending fuel subsidies is projected to cut federal deficit spending each year over five years."
    trace = verifier.verify_claim(claim_para, passages=[p], target_partition="Right")

    assert trace.provenance_type in ["PARAPHRASE", "VERBATIM"]
    assert trace.source_id == "PASS-P02"
    assert trace.char_offset is not None


def test_paraphrase_verifier_contradiction_rejection():
    p = Passage(
        passage_id="PASS-P03",
        doc_id="DOC-D03",
        partition_id="Right",
        topic_id="fuel-subsidies",
        title="Fiscal Review",
        text="Eliminating fuel subsidies will reduce federal debt expenditure across five years.",
        char_start=0,
        char_end=84,
        source="MultiOpEd"
    )
    verifier = ParaphraseVerifier()
    # Direct contradiction: increase instead of reduce
    claim_contra = "Eliminating fuel subsidies will substantially increase federal debt expenditure."
    trace = verifier.verify_claim(claim_contra, passages=[p], target_partition="Right")

    assert trace.provenance_type == "UNGROUNDED"
    assert trace.source_id is None


def test_paraphrase_verifier_empty_passages():
    verifier = ParaphraseVerifier()
    trace = verifier.verify_claim("Some arbitrary claim.", passages=[])
    assert trace.provenance_type == "UNGROUNDED"
    assert trace.source_id is None


def test_mock_encoder_is_deterministic_across_processes():
    """Built-in hash() is salted per process; the mock encoder must not depend on it."""
    import subprocess, sys
    code = (
        "from perspectivetrace.provenance.paraphrase import MockDenseEncoder as E;"
        "e=E();v=e.encode_passages(['fuel subsidies reduce federal debt','carbon taxes spur efficiency']);"
        "print(round(float(e.compute_similarity(v[0],v[1])),6), v[0].argmax())"
    )
    outs = {
        subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, check=True,
            env={**__import__("os").environ, "PYTHONHASHSEED": seed},
        ).stdout
        for seed in ("1", "2", "3", "4")
    }
    assert len(outs) == 1


def test_no_cross_partition_fallback():
    """A Right-partition claim must never be grounded in Left-partition evidence."""
    left = Passage(
        passage_id="PASS-L01", doc_id="DOC-L01", partition_id="Left", topic_id="fuel-subsidies",
        title="Public Protection",
        text="Eliminating fuel subsidies will reduce federal debt expenditure by 1.8% annually across five years.",
        char_start=0, char_end=99, source="MultiOpEd",
    )
    trace = ParaphraseVerifier().verify_claim(left.text, passages=[left], target_partition="Right")
    assert trace.provenance_type == "UNGROUNDED"
    assert trace.source_id is None


def test_factoid_mismatch_detection():
    src = "The regional pilot program enrolled 1,200 participants across four suburban municipalities."
    assert detect_factoid_mismatch(src, "The regional pilot program enrolled 85,000 participants across four suburban municipalities.") == ["numeric_mismatch"]
    assert detect_factoid_mismatch(src, "The regional pilot program enrolled 1200 participants across four suburban municipalities.") == []
    assert "entity_mismatch" in detect_factoid_mismatch(
        "The European Union enacted strict antitrust guidelines.",
        "The Japanese Ministry of Finance enacted strict antitrust guidelines.",
    )


def test_verifier_rejects_numeric_hallucination():
    p = Passage(
        passage_id="PASS-P09", doc_id="DOC-D09", partition_id="Right", topic_id="fuel-subsidies",
        title="Fiscal Review",
        text="Eliminating fuel subsidies will reduce federal debt expenditure by 1.8% annually across five years.",
        char_start=0, char_end=99, source="MultiOpEd",
    )
    claim = "Eliminating fuel subsidies will reduce federal debt expenditure by 28.5% annually across five years."
    trace = ParaphraseVerifier(min_ngram=50).verify_claim(claim, passages=[p], target_partition="Right")
    assert trace.provenance_type == "UNGROUNDED"
    assert "numeric_mismatch" in trace.factoid_flags