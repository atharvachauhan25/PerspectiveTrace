"""Unit tests for Stage 3 Paraphrase Calibration Benchmark."""

import json
from pathlib import Path
from perspectivetrace.provenance.calibration import (
    CALIBRATION_50_PAIRS,
    run_paraphrase_calibration,
    score_pairs,
    sweep_thresholds,
)


def test_calibration_dataset_integrity():
    assert len(CALIBRATION_50_PAIRS) == 50, "Calibration dataset must contain exactly 50 pairs"
    
    categories = {p["category"] for p in CALIBRATION_50_PAIRS}
    assert "lexical_paraphrase" in categories
    assert "syntactic_paraphrase" in categories
    assert "contradiction_inversion" in categories
    assert "numerical_hallucination" in categories
    assert "ungrounded_topic" in categories

    true_count = sum(1 for p in CALIBRATION_50_PAIRS if p["ground_truth_paraphrase"])
    false_count = sum(1 for p in CALIBRATION_50_PAIRS if not p["ground_truth_paraphrase"])
    assert true_count == 25, "Must contain exactly 25 authentic positive paraphrases"
    assert false_count == 25, "Must contain exactly 25 negative/hallucinated pairs"


def test_run_paraphrase_calibration(tmp_path):
    table_file = tmp_path / "test_calibration.json"
    summary = run_paraphrase_calibration(
        pairs=CALIBRATION_50_PAIRS[:10],
        output_table_path=table_file
    )

    assert summary["benchmark_size"] == 10
    assert "accuracy" in summary
    assert "precision" in summary
    assert "recall" in summary
    assert "f1_score" in summary
    assert table_file.exists()


def test_calibration_summary_declares_backends_and_is_reproducible():
    a = run_paraphrase_calibration()
    b = run_paraphrase_calibration()
    assert a == b
    assert set(a["backends"]) == {"encoder_is_mock", "nli_is_mock", "aligner_is_mock"}
    # Calibration must apply the same factoid rule as production
    assert all(r["status"] != "FP" or not r["factoid_flags"] for r in a["records"])


def test_sweep_thresholds_returns_json_serializable_ranked_results():
    best = sweep_thresholds(score_pairs(CALIBRATION_50_PAIRS), top_k=3)
    json.dumps(best)
    assert len(best) == 3
    assert best[0]["f1"] >= best[-1]["f1"]