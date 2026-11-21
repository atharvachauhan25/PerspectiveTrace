"""Unit tests for SuffixArrayProvenanceIndex (OLMoTrace Adaptation).

Tests:
1. Integer tokenization and pydivsufsort suffix-array construction.
2. 6-token boundary condition (n >= 6 verbatim match vs n < 6).
3. Document separator barrier (matches must NOT bleed across doc boundaries).
4. Exact character offset recovery [char_start, char_end] against raw document text.
5. Stopword-only rarity filter (OLMoTrace adaptation).
"""

from perspectivetrace.schemas import Passage
from perspectivetrace.provenance.suffix_array import SuffixArrayProvenanceIndex


def test_suffix_array_exact_6gram_match():
    p1 = Passage(
        passage_id="PASS-RIGHT-101",
        doc_id="DOC-RIGHT-101",
        partition_id="Right",
        topic_id="fuel-subsidies",
        title="Fiscal Realities",
        text="Eliminating fuel subsidies will reduce federal debt expenditure by 1.8% annually across five years.",
        char_start=0,
        char_end=len("Eliminating fuel subsidies will reduce federal debt expenditure by 1.8% annually across five years."),
        source="MultiOpEd"
    )
    p2 = Passage(
        passage_id="PASS-LEFT-201",
        doc_id="DOC-LEFT-201",
        partition_id="Left",
        topic_id="fuel-subsidies",
        title="Public Transport Protection",
        text="Targeted fuel caps protect vulnerable households from acute inflationary shocks in regional logistics.",
        char_start=0,
        char_end=len("Targeted fuel caps protect vulnerable households from acute inflationary shocks in regional logistics."),
        source="MultiOpEd"
    )

    index = SuffixArrayProvenanceIndex(passages=[p1, p2], min_ngram=6)

    claim_verbatim = "We project this will reduce federal debt expenditure by 1.8% annually across sectors."
    matches = index.find_all_matches(claim_verbatim, target_partition="Right")

    assert len(matches) >= 1, "Should detect at least one verbatim span match"
    match = matches[0]
    assert match.source_id == "PASS-RIGHT-101"
    assert match.source_partition == "Right"
    assert match.token_count >= 6

    c_start, c_end = match.char_offset
    extracted_source_span = p1.text[c_start:c_end]
    assert "reduce federal debt expenditure by 1.8% annually" in extracted_source_span.lower()


def test_separator_prevents_cross_document_bleed():
    p1 = Passage(
        passage_id="P1",
        doc_id="D1",
        partition_id="A",
        topic_id="T1",
        title="Title 1",
        text="The president signed the treaty yesterday morning.",
        char_start=0,
        char_end=len("The president signed the treaty yesterday morning."),
        source="Test"
    )
    p2 = Passage(
        passage_id="P2",
        doc_id="D2",
        partition_id="A",
        topic_id="T1",
        title="Title 2",
        text="Tomorrow morning the senate will convene early.",
        char_start=0,
        char_end=len("Tomorrow morning the senate will convene early."),
        source="Test"
    )

    index = SuffixArrayProvenanceIndex(passages=[p1, p2], min_ngram=6)

    artificial_crossing = "yesterday morning tomorrow morning the senate will"
    matches = index.find_all_matches(artificial_crossing)

    for m in matches:
        assert m.token_count < 6, "Match must not bleed across documents"


def test_sub_6gram_rejection():
    p = Passage(
        passage_id="P1",
        doc_id="D1",
        partition_id="A",
        topic_id="T1",
        title="Test",
        text="Global market investments show steady recovery.",
        char_start=0,
        char_end=len("Global market investments show steady recovery."),
        source="Test"
    )
    index = SuffixArrayProvenanceIndex(passages=[p], min_ngram=6)
    claim_short = "We observe steady recovery in indices."
    short_matches = index.find_all_matches(claim_short)
    assert len(short_matches) == 0, "Matches with n < 6 must be excluded"


def test_stopword_rarity_filter():
    p = Passage(
        passage_id="P1",
        doc_id="D1",
        partition_id="A",
        topic_id="T1",
        title="Test",
        text="This is what it was all about and then some more of that.",
        char_start=0,
        char_end=len("This is what it was all about and then some more of that."),
        source="Test"
    )
    index = SuffixArrayProvenanceIndex(passages=[p], min_ngram=6)
    claim = "This is what it was all about and then some."
    matches = index.find_all_matches(claim)
    assert len(matches) == 0, "Stopword-only spans must be dropped"


def test_evaluate_claim_verbatim():
    p = Passage(
        passage_id="PASS-RIGHT-101",
        doc_id="DOC-RIGHT-101",
        partition_id="Right",
        topic_id="fuel-subsidies",
        title="Fiscal Realities",
        text="Eliminating fuel subsidies will reduce federal debt expenditure by 1.8% annually across five years.",
        char_start=0,
        char_end=100,
        source="MultiOpEd"
    )
    index = SuffixArrayProvenanceIndex(passages=[p], min_ngram=6)
    claim = "As noted earlier, will reduce federal debt expenditure by 1.8% annually in projections."
    trace = index.evaluate_claim_provenance(claim, target_partition="Right")

    assert trace.provenance_type == "VERBATIM"
    assert trace.source_id == "PASS-RIGHT-101"
    assert trace.source_title == "Fiscal Realities"
    assert trace.ngram_len >= 6
    assert trace.char_offset is not None
    assert trace.cosine_sim == 1.0
    assert trace.nli_entailment_prob == 1.0


def test_evaluate_claim_ungrounded():
    p = Passage(
        passage_id="PASS-RIGHT-101",
        doc_id="DOC-RIGHT-101",
        partition_id="Right",
        topic_id="fuel-subsidies",
        title="Fiscal Realities",
        text="Eliminating fuel subsidies will reduce federal debt expenditure by 1.8% annually across five years.",
        char_start=0,
        char_end=100,
        source="MultiOpEd"
    )
    index = SuffixArrayProvenanceIndex(passages=[p], min_ngram=6)
    hallucinated_claim = "Quantum computing algorithms completely revolutionized space telemetry yesterday."
    trace = index.evaluate_claim_provenance(hallucinated_claim, target_partition="Right")

    assert trace.provenance_type == "UNGROUNDED"
    assert trace.source_id is None
    assert trace.char_offset is None
    assert trace.ngram_len == 0


def test_suffix_array_empty_passages():
    index = SuffixArrayProvenanceIndex(passages=[], min_ngram=6)
    matches = index.find_all_matches("Some arbitrary query claim statement.")
    assert matches == []

    trace = index.evaluate_claim_provenance("Some arbitrary query claim statement.", target_partition="Right")
    assert trace.provenance_type == "UNGROUNDED"
    assert trace.source_id is None
