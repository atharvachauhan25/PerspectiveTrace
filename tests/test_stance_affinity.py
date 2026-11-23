"""Tests for NLI Stance-Affinity Space & Stance Divergence Metric (Day 3 / 23 Nov).

Verifies:
1. Stance-affinity vector projection into R^K.
2. Mean pairwise cosine divergence Delta_div between opposing front positions.
3. Stance divergence collapse under synthetic neutral-merged controls (B2 AutoJourn style).
4. Stance bleed detection when a front aligns more with a competing partition.
5. Neutral framing balance evaluation.
6. End-to-end evaluation on PerspectiveReport and RetrievalBundle.
7. Validation on the 5 Gate G1 gold dev reference reports.
"""

from __future__ import annotations

from pathlib import Path
import pytest
import numpy as np

from perspectivetrace.provenance.affinity import (
    StanceAffinityProjector,
    StanceAffinityVector,
    StanceDivergenceResult,
    run_dev_divergence_validation,
)
from perspectivetrace.provenance.nli import DeBERTaNLIScorer
from perspectivetrace.schemas import (
    DocumentedItem,
    Front,
    Passage,
    PerspectiveReport,
    RetrievalBundle,
    RetrievalHit,
)


def _make_passage(passage_id: str, partition_id: str, text: str, title: str = "Test") -> Passage:
    return Passage(
        passage_id=passage_id,
        doc_id=f"DOC-{passage_id}",
        partition_id=partition_id,
        topic_id="fuel_subsidies",
        title=title,
        text=text,
        char_start=0,
        char_end=len(text),
        source="test_fixture",
    )


class _ConstantNLI:
    """Deterministic stand-in scorer: returns the same entailment probability for every pair."""

    def __init__(self, value: float) -> None:
        self.value = value

    def predict_entailment(self, premise: str, hypothesis: str) -> float:
        return self.value


def _find_reference_dir() -> Path:
    """Locate artifacts/reference_reports regardless of the pytest working directory."""
    for base in [Path.cwd(), *Path(__file__).resolve().parents]:
        candidate = base / "artifacts" / "reference_reports"
        if candidate.is_dir():
            return candidate
    return Path("artifacts/reference_reports")


@pytest.fixture
def mock_nli_scorer() -> DeBERTaNLIScorer:
    return DeBERTaNLIScorer(use_mock=True)


@pytest.fixture
def sample_partitions() -> dict[str, list[Passage]]:
    return {
        "A": [
            _make_passage(
                "PASS-A1",
                "A",
                "Fuel subsidies protect low-income households from inflationary energy shocks and ensure affordable transportation.",
                "Fuel Subsidy Defense"
            ),
            _make_passage(
                "PASS-A2",
                "A",
                "Maintaining price caps on retail fuel prevents immediate cost-of-living spikes for vulnerable commuters.",
                "Consumer Stability"
            ),
        ],
        "B": [
            _make_passage(
                "PASS-B1",
                "B",
                "Fuel subsidies deplete national fiscal reserves, disproportionately benefit wealthy vehicle owners, and disincentivize clean energy adoption.",
                "Fiscal Transition"
            ),
            _make_passage(
                "PASS-B2",
                "B",
                "Phasing out fossil subsidies frees critical state capital for renewable grid infrastructure and accelerates emissions reduction.",
                "Clean Climate Shift"
            ),
        ]
    }


def test_affinity_vector_projection(mock_nli_scorer, sample_partitions):
    projector = StanceAffinityProjector(mock_nli_scorer)
    stmt_a = "Subsidies cushion vulnerable households against severe fuel price surges."
    vec_a = projector.project(stmt_a, sample_partitions)

    assert isinstance(vec_a, StanceAffinityVector)
    assert not vec_a.is_zero_vector
    assert "A" in vec_a.raw_affinity
    assert "B" in vec_a.raw_affinity
    # Should have higher affinity to partition A
    assert vec_a.raw_affinity["A"] > vec_a.raw_affinity["B"]
    assert vec_a.winning_partition == "A"
    assert vec_a.margin > 0.0

    # L2 norm of normalized vector should be 1.0
    norm_vals = list(vec_a.normalized_affinity.values())
    assert pytest.approx(float(np.linalg.norm(norm_vals)), abs=1e-3) == 1.0


def test_stance_divergence_opposing_fronts(mock_nli_scorer, sample_partitions):
    projector = StanceAffinityProjector(mock_nli_scorer, divergence_threshold=0.40)
    positions = {
        "Front_A": "Subsidies protect low-income families from immediate transportation cost shocks.",
        "Front_B": "Phasing out fossil subsidies prevents fiscal deficit and redirects capital to clean renewables."
    }

    result = projector.compute_divergence(positions, sample_partitions)
    assert isinstance(result, StanceDivergenceResult)
    assert result.mean_divergence >= 0.40
    assert result.is_distinct is True
    assert "Front_A vs Front_B" in result.pairwise_distances
    assert result.pairwise_distances["Front_A vs Front_B"] >= 0.40


def test_stance_divergence_neutral_collapse(mock_nli_scorer, sample_partitions):
    projector = StanceAffinityProjector(mock_nli_scorer, divergence_threshold=0.40)
    # Neutral/merged statements where both positions say essentially the same balanced thing
    positions = {
        "Front_A": "Energy policy requires balancing public affordability with long-term fiscal discipline.",
        "Front_B": "Energy reforms must balance consumer fuel costs against sustainable budget requirements."
    }

    result = projector.compute_divergence(positions, sample_partitions)
    # Divergence should collapse because both positions exhibit identical affinity profiles
    assert result.mean_divergence < 0.25
    assert result.pairwise_similarities["Front_A vs Front_B"] > 0.75
    assert result.is_distinct is False


def test_stance_bleed_detection(mock_nli_scorer, sample_partitions):
    projector = StanceAffinityProjector(mock_nli_scorer)
    # Position labeled Front_A, but text clearly argues the partition B case
    positions = {
        "Front_A": "Phasing out fossil subsidies frees state capital for renewable grid infrastructure and accelerates emissions reduction."
    }
    assigned = {"Front_A": "A"}

    result = projector.compute_divergence(positions, sample_partitions, assigned_partitions=assigned)
    assert len(result.stance_bleed_flags) > 0
    assert "higher affinity with competing partition 'B'" in result.stance_bleed_flags[0]


def test_empty_partition_handling(mock_nli_scorer):
    projector = StanceAffinityProjector(mock_nli_scorer)
    partitions = {
        "A": [_make_passage("P1", "A", "Subsidies help consumers.")],
        "B": []  # empty partition
    }

    vec = projector.project("Subsidies help consumers.", partitions)
    assert vec.raw_affinity["B"] == 0.0
    assert vec.normalized_affinity["B"] == 0.0
    assert vec.winning_partition == "A"


def test_zero_vector_ungrounded_statement(mock_nli_scorer, sample_partitions):
    projector = StanceAffinityProjector(mock_nli_scorer)
    ungrounded_stmt = "Extraterrestrial spacecraft were sighted over the desert."
    vec = projector.project(ungrounded_stmt, sample_partitions)

    assert vec.is_zero_vector is True
    assert vec.winning_partition is None
    assert vec.max_affinity == 0.0


def test_framing_balance(mock_nli_scorer, sample_partitions):
    projector = StanceAffinityProjector(mock_nli_scorer, framing_tolerance=0.25)

    # Neutral framing mentioning aspects of both sides
    neutral_text = "The debate weighs protecting vulnerable consumers from cost shocks against the fiscal imperative of transitioning to clean energy."
    delta, is_balanced = projector.compute_framing_balance(neutral_text, sample_partitions)

    assert isinstance(delta, float)
    assert isinstance(is_balanced, bool)
    assert 0.0 <= delta <= 1.0
    assert is_balanced == (delta <= 0.25)


def test_framing_balance_single_partition_is_trivially_balanced(mock_nli_scorer):
    projector = StanceAffinityProjector(mock_nli_scorer)
    delta, is_balanced = projector.compute_framing_balance(
        "Subsidies help consumers.", {"A": [_make_passage("P1", "A", "Subsidies help consumers.")]}
    )
    assert (delta, is_balanced) == (0.0, True)


def test_evaluate_report_end_to_end(mock_nli_scorer, sample_partitions):
    projector = StanceAffinityProjector(mock_nli_scorer)

    report = PerspectiveReport(
        report_id="dev_01",
        query_topic="Fuel Subsidies vs Fiscal Transition",
        neutral_framing="Debate between short-term consumer protection and long-term renewable transition.",
        fronts=[
            Front(
                front_id="FRONT-A",
                partition_id="A",
                stance_label="Pro-Subsidy",
                reactions=[
                    DocumentedItem(
                        item_id="DOC-1",
                        statement="Subsidies protect low-income households from severe inflation shocks.",
                    )
                ],
                proposals=[],
                proposal_status="no_proposal_found_in_retrieved_evidence",
            ),
            Front(
                front_id="FRONT-B",
                partition_id="B",
                stance_label="Pro-Transition",
                reactions=[
                    DocumentedItem(
                        item_id="DOC-2",
                        statement="Ending fossil subsidies frees fiscal budget to fund clean energy transition.",
                    )
                ],
                proposals=[],
                proposal_status="no_proposal_found_in_retrieved_evidence",
            ),
        ],
    )

    bundle = RetrievalBundle(
        query="fuel subsidies",
        hits_by_partition={
            part: [
                RetrievalHit(passage=p, score=1.0, rank=i + 1, retriever="dense")
                for i, p in enumerate(passages)
            ]
            for part, passages in sample_partitions.items()
        },
        pooled_hits=[],
        retriever="dense",
        k_per_partition=2,
        corpus_version="v1.0",
        index_version="dev_bge_large",
        token_budget=1000,
        retrieval_latency_ms=1.2,
    )

    result = projector.evaluate_report(report, bundle)
    assert result.mean_divergence > 0.35
    assert result.framing_balance_delta is not None
    assert result.framing_is_balanced is not None

    d = result.to_dict()
    assert "mean_divergence" in d
    assert "pairwise_distances" in d
    assert "affinity_vectors" in d


def test_dev_reference_reports_divergence_validation(mock_nli_scorer, tmp_path):
    ref_dir = _find_reference_dir()
    if not list(ref_dir.glob("dev_*.json")):
        pytest.skip(f"no dev reference reports found under {ref_dir}")
    # Write to tmp_path so running the tests never overwrites the committed artifact table.
    out_table = tmp_path / "tables" / "stance_divergence_validation.json"

    summary = run_dev_divergence_validation(
        reference_reports_dir=ref_dir,
        output_path=out_table,
        nli_scorer=mock_nli_scorer,
    )

    assert summary["num_reports_evaluated"] == 5
    assert summary["mean_gold_divergence"] > summary["mean_merged_divergence"]
    # Gold reference reports should have markedly higher divergence than synthetic neutral-merged controls
    assert summary["divergence_margin"] > 0.20
    assert summary["nli_backend"] in {"mock", "model", "unknown"}
    assert out_table.exists()


def _two_front_report() -> PerspectiveReport:
    def front(fid: str, part: str, label: str, text: str) -> Front:
        return Front(
            front_id=fid,
            partition_id=part,
            stance_label=label,
            reactions=[DocumentedItem(item_id=f"DOC-{fid}", statement=text)],
            proposals=[],
            proposal_status="no_proposal_found_in_retrieved_evidence",
        )

    return PerspectiveReport(
        report_id="stub_01",
        query_topic="Stub topic",
        neutral_framing="Stub framing.",
        fronts=[
            front("FRONT-A", "A", "Side A", "Claim from side A."),
            front("FRONT-B", "B", "Side B", "Claim from side B."),
        ],
    )


def test_stance_bleed_tie_is_flagged():
    # Equal affinity to both partitions: the position cannot be attributed to its own side.
    partitions = {
        "A": [_make_passage("PA", "A", "Text A.")],
        "B": [_make_passage("PB", "B", "Text B.")],
    }
    projector = StanceAffinityProjector(_ConstantNLI(0.8))
    for assigned in ("A", "B"):  # result must not depend on alphabetical tie-breaking
        result = projector.compute_divergence(
            {"Pos": "Some statement."}, partitions, assigned_partitions={"Pos": assigned}
        )
        assert len(result.stance_bleed_flags) == 1
        assert "equal affinity" in result.stance_bleed_flags[0]


def test_zero_vector_is_not_reported_as_bleed():
    partitions = {
        "A": [_make_passage("PA", "A", "Text A.")],
        "B": [_make_passage("PB", "B", "Text B.")],
    }
    projector = StanceAffinityProjector(_ConstantNLI(0.0))
    result = projector.compute_divergence(
        {"Pos": "Some statement."}, partitions, assigned_partitions={"Pos": "A"}
    )
    assert result.affinity_vectors["Pos"].is_zero_vector is True
    assert result.stance_bleed_flags == []


def test_evaluate_report_keeps_empty_partitions():
    # An empty partition must stay in the affinity space (as a 0.0 dimension), not be dropped.
    a_passage = _make_passage("PA", "A", "Text A.")
    bundle = RetrievalBundle(
        query="stub",
        hits_by_partition={
            "A": [RetrievalHit(passage=a_passage, score=1.0, rank=1, retriever="dense")],
            "B": [],
        },
        pooled_hits=[],
        retriever="dense",
        k_per_partition=1,
        corpus_version="v1.0",
        index_version="stub",
        token_budget=1000,
        retrieval_latency_ms=0.1,
    )
    projector = StanceAffinityProjector(_ConstantNLI(0.9))
    result = projector.evaluate_report(_two_front_report(), bundle)
    for vec in result.affinity_vectors.values():
        assert set(vec.raw_affinity) == {"A", "B"}
        assert vec.raw_affinity["B"] == 0.0