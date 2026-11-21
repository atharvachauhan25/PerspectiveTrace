"""Verification of DeBERTa-v3 NLI label ordering."""

from perspectivetrace.provenance.nli import DeBERTaNLIScorer


def test_label_mapping_contract():
    scorer = DeBERTaNLIScorer(use_mock=True)
    mapping = scorer.get_label_mapping()
    
    assert mapping["entailment_idx"] is not None
    assert mapping["id2label"][mapping["entailment_idx"]] == "entailment"
    assert mapping["contradiction_idx"] is not None
    assert mapping["id2label"][mapping["contradiction_idx"]] == "contradiction"


def test_mock_entailment_scoring():
    scorer = DeBERTaNLIScorer(use_mock=True)
    premise = "The government plans to terminate diesel fuel subsidies next quarter."
    hyp_entail = "Diesel subsidies are planned to be terminated by the government."
    hyp_unrelated = "Astronauts successfully landed on the lunar surface."

    score_entail = scorer.predict_entailment(premise, hyp_entail)
    score_unrelated = scorer.predict_entailment(premise, hyp_unrelated)

    assert score_entail > score_unrelated
    assert score_entail > 0.5
