"""NLI Stance-Affinity Space & Stance Divergence Metric.

Project proposal Stage 4 / Metric §6.2:
- Stance-Affinity Vector: Projects any claim, position, or framing statement into
  the multi-partition evidence space R^K:
      v(o) = [phi_NLI(o, D(C_1)), phi_NLI(o, D(C_2)), ..., phi_NLI(o, D(C_K))]
  where phi_NLI(o, D(C_k)) = max_{d in D(C_k)} P(entail | premise=d, hypothesis=o).

- Stance Divergence (Delta_div):
  Computes the mean pairwise cosine distance in the NLI stance-affinity space
  between opposing front positions {o_1, ..., o_M}:
      Delta_div = 1 / binom(M, 2) * sum_{i < j} (1 - cos(v(o_i), v(o_j)))
  Evaluates whether contested positions remain distinct rather than collapsing into
  unattributed neutral "mush" (as in B2 Neutral-Merge RAG).

- Stance Bleed:
  Flags positions whose affinity to the assigned target partition is not strictly
  higher than their best affinity to any competing partition:
      v(o_k)[C_target] <= max_{j != target} v(o_k)[C_j]
  Ties are flagged (the position cannot be attributed to its own side). Zero
  vectors (no evidence affinity at all) are ungrounded rather than "bled" and are
  not flagged here.

- Framing Balance:
  Measures bias in the neutral framing across partitions:
      Delta_framing = max_k v(F)[k] - min_k v(F)[k] <= tolerance (default 0.25).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from perspectivetrace.schemas import (
    Front,
    Passage,
    PerspectiveReport,
    RetrievalBundle,
    RetrievalHit,
)


@dataclass
class StanceAffinityVector:
    """NLI entailment profile of a statement across evidence partitions."""

    statement: str
    raw_affinity: Dict[str, float]
    normalized_affinity: Dict[str, float]
    winning_partition: Optional[str]
    max_affinity: float
    competing_max_affinity: float
    margin: float
    is_zero_vector: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class StanceDivergenceResult:
    """Result of evaluating stance divergence across report fronts or positions."""

    mean_divergence: float
    pairwise_distances: Dict[str, float]
    pairwise_similarities: Dict[str, float]
    affinity_vectors: Dict[str, StanceAffinityVector]
    is_distinct: bool
    stance_bleed_flags: List[str] = field(default_factory=list)
    framing_balance_delta: Optional[float] = None
    framing_is_balanced: Optional[bool] = None
    threshold: float = 0.50

    def to_dict(self) -> Dict[str, Any]:
        return {
            "mean_divergence": round(self.mean_divergence, 4),
            "is_distinct": self.is_distinct,
            "threshold": self.threshold,
            "pairwise_distances": {k: round(v, 4) for k, v in self.pairwise_distances.items()},
            "pairwise_similarities": {k: round(v, 4) for k, v in self.pairwise_similarities.items()},
            "affinity_vectors": {k: v.to_dict() for k, v in self.affinity_vectors.items()},
            "stance_bleed_flags": self.stance_bleed_flags,
            "framing_balance_delta": round(self.framing_balance_delta, 4) if self.framing_balance_delta is not None else None,
            "framing_is_balanced": self.framing_is_balanced,
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)


class StanceAffinityProjector:
    """Projects claims and positions into the NLI stance-affinity space."""

    def __init__(
        self,
        nli_scorer: Any,
        *,
        divergence_threshold: float = 0.50,
        framing_tolerance: float = 0.25,
    ) -> None:
        self.nli_scorer = nli_scorer
        self.divergence_threshold = divergence_threshold
        self.framing_tolerance = framing_tolerance

    def project(
        self,
        statement: str,
        partitions: Dict[str, Sequence[Passage]],
    ) -> StanceAffinityVector:
        """Project a single statement into R^K where K is the number of partitions.

        Args:
            statement: Position or claim text to evaluate.
            partitions: Dict mapping partition IDs to retrieved passages.

        Returns:
            StanceAffinityVector with raw and L2-normalized affinities.
        """
        raw_affinity: Dict[str, float] = {}
        cleaned_stmt = statement.strip()

        for part_id, passages in sorted(partitions.items()):
            if not passages or not cleaned_stmt:
                raw_affinity[part_id] = 0.0
                continue

            max_p = 0.0
            for passage in passages:
                text = getattr(passage, "text", "")
                if not text:
                    continue
                p_val = float(self.nli_scorer.predict_entailment(premise=text, hypothesis=cleaned_stmt))
                if p_val > max_p:
                    max_p = p_val
            raw_affinity[part_id] = round(max_p, 4)

        vec = np.array([raw_affinity[k] for k in sorted(raw_affinity)], dtype=float)
        norm = float(np.linalg.norm(vec))

        if norm > 1e-9:
            norm_vec = vec / norm
            is_zero = False
            normalized = {k: round(float(norm_vec[i]), 4) for i, k in enumerate(sorted(raw_affinity))}
        else:
            is_zero = True
            normalized = {k: 0.0 for k in sorted(raw_affinity)}

        # Find winning partition and margin
        sorted_parts = sorted(raw_affinity.items(), key=lambda kv: kv[1], reverse=True)
        if sorted_parts and sorted_parts[0][1] > 0.0:
            winning_part = sorted_parts[0][0]
            max_aff = sorted_parts[0][1]
            competing_aff = sorted_parts[1][1] if len(sorted_parts) > 1 else 0.0
            margin = round(max_aff - competing_aff, 4)
        else:
            winning_part = None
            max_aff = 0.0
            competing_aff = 0.0
            margin = 0.0

        return StanceAffinityVector(
            statement=cleaned_stmt,
            raw_affinity=raw_affinity,
            normalized_affinity=normalized,
            winning_partition=winning_part,
            max_affinity=max_aff,
            competing_max_affinity=competing_aff,
            margin=margin,
            is_zero_vector=is_zero,
        )

    def compute_divergence(
        self,
        positions: Dict[str, str],
        partitions: Dict[str, Sequence[Passage]],
        *,
        assigned_partitions: Optional[Dict[str, str]] = None,
    ) -> StanceDivergenceResult:
        """Compute pairwise cosine distance in NLI stance-affinity space.

        Args:
            positions: Mapping of label/ID to position statement (e.g. {"Front_A": "...", "Front_B": "..."}).
            partitions: Dict mapping partition IDs to passages.
            assigned_partitions: Optional mapping of position label to expected partition ID
                                 for stance bleed detection.

        Returns:
            StanceDivergenceResult.
        """
        keys = list(positions.keys())
        affinity_vectors: Dict[str, StanceAffinityVector] = {}

        for k in keys:
            affinity_vectors[k] = self.project(positions[k], partitions)

        pairwise_dist: Dict[str, float] = {}
        pairwise_sim: Dict[str, float] = {}
        dist_values: List[float] = []

        for i in range(len(keys)):
            for j in range(i + 1, len(keys)):
                k1, k2 = keys[i], keys[j]
                pair_name = f"{k1} vs {k2}"
                v1 = affinity_vectors[k1]
                v2 = affinity_vectors[k2]

                if v1.is_zero_vector and v2.is_zero_vector:
                    # Both positions lack evidence affinity -> 0 divergence (both ungrounded)
                    sim = 1.0
                    dist = 0.0
                elif v1.is_zero_vector or v2.is_zero_vector:
                    # One has evidence affinity, the other doesn't -> maximal divergence
                    sim = 0.0
                    dist = 1.0
                else:
                    vec1 = np.array([v1.normalized_affinity[p] for p in sorted(v1.normalized_affinity)], dtype=float)
                    vec2 = np.array([v2.normalized_affinity[p] for p in sorted(v2.normalized_affinity)], dtype=float)
                    sim = float(np.dot(vec1, vec2))
                    # Clamp to [-1, 1] for numerical precision
                    sim = max(-1.0, min(1.0, sim))
                    # Cosine distance
                    dist = 1.0 - sim

                pairwise_sim[pair_name] = round(sim, 4)
                pairwise_dist[pair_name] = round(dist, 4)
                dist_values.append(dist)

        mean_div = float(np.mean(dist_values)) if dist_values else 0.0

        # Check for stance bleed: target affinity must be strictly greater than the best
        # competing affinity (v[target] <= max_{j != target} v[j] -> flag).
        bleed_flags: List[str] = []
        if assigned_partitions:
            for pos_id, assigned_part in assigned_partitions.items():
                v = affinity_vectors.get(pos_id)
                if v is None or v.is_zero_vector:
                    continue
                target_aff = v.raw_affinity.get(assigned_part, 0.0)
                competitors = {p: a for p, a in v.raw_affinity.items() if p != assigned_part}
                if not competitors:
                    continue
                best_part = max(sorted(competitors), key=lambda p: competitors[p])
                best_aff = competitors[best_part]
                if best_aff > target_aff:
                    bleed_flags.append(
                        f"Position '{pos_id}' assigned to '{assigned_part}' has higher affinity "
                        f"with competing partition '{best_part}' "
                        f"({best_aff} vs {target_aff}; margin: {round(best_aff - target_aff, 4)})."
                    )
                elif best_aff == target_aff:
                    bleed_flags.append(
                        f"Position '{pos_id}' assigned to '{assigned_part}' has equal affinity "
                        f"with competing partition '{best_part}' ({best_aff}); "
                        f"cannot be attributed to its assigned side."
                    )

        return StanceDivergenceResult(
            mean_divergence=round(mean_div, 4),
            pairwise_distances=pairwise_dist,
            pairwise_similarities=pairwise_sim,
            affinity_vectors=affinity_vectors,
            is_distinct=bool(mean_div >= self.divergence_threshold),
            stance_bleed_flags=bleed_flags,
            threshold=self.divergence_threshold,
        )

    def compute_framing_balance(
        self,
        framing_statement: str,
        partitions: Dict[str, Sequence[Passage]],
    ) -> Tuple[float, bool]:
        """Compute neutral framing entailment balance across partitions.

        Args:
            framing_statement: Neutral background / context text.
            partitions: Dict mapping partition IDs to passages.

        Returns:
            Tuple of (delta, is_balanced).
        """
        vec = self.project(framing_statement, partitions)
        affinities = list(vec.raw_affinity.values())
        if not affinities or len(affinities) < 2:
            return 0.0, True

        delta = round(max(affinities) - min(affinities), 4)
        is_balanced = bool(delta <= self.framing_tolerance)
        return delta, is_balanced

    def evaluate_report(
        self,
        report: PerspectiveReport,
        bundle: RetrievalBundle,
    ) -> StanceDivergenceResult:
        """Evaluate stance divergence and framing balance for an end-to-end PerspectiveReport.

        Args:
            report: PerspectiveReport with front positions.
            bundle: RetrievalBundle with partition-separated hits.

        Returns:
            StanceDivergenceResult annotated with framing balance.
        """
        # Keep empty partitions: project() scores them 0.0, so K (the dimensionality of the
        # affinity space) stays fixed and framing balance sees the missing side.
        partitions: Dict[str, List[Passage]] = {
            part: [hit.passage for hit in hits]
            for part, hits in bundle.hits_by_partition.items()
        }

        # Extract primary position text for each front
        positions: Dict[str, str] = {}
        assigned_parts: Dict[str, str] = {}

        for front in report.fronts:
            primary_items = front.proposals if front.proposals else front.reactions
            if primary_items:
                statements = [item.statement.strip() for item in primary_items if item.statement.strip()]
                pos_text = " ".join(statements)
            else:
                pos_text = front.stance_label

            label = f"{front.front_id} ({front.stance_label})"
            positions[label] = pos_text
            assigned_parts[label] = front.partition_id

        div_result = self.compute_divergence(
            positions=positions,
            partitions=partitions,
            assigned_partitions=assigned_parts,
        )

        # Attach framing balance
        if report.neutral_framing:
            delta, balanced = self.compute_framing_balance(report.neutral_framing, partitions)
            div_result.framing_balance_delta = delta
            div_result.framing_is_balanced = balanced

        return div_result


def run_dev_divergence_validation(
    reference_reports_dir: str | Path,
    output_path: Optional[str | Path] = None,
    nli_scorer: Optional[Any] = None,
) -> Dict[str, Any]:
    """Validate stance divergence metric on the Gate G1 dev reference reports.

    Tests that:
    1. Genuinely distinct opposing front positions yield high stance divergence (>= 0.50).
    2. Synthetic merged/neutral control outputs yield collapsed divergence (< 0.20).

    Caveat: the synthetic bundle is built from each front's own statements, and the merged
    control repeats one identical sentence for every front, so gold divergence is high and
    merged divergence is 0 largely by construction. This is a sanity check of the metric
    plumbing, not evidence that real retrieved evidence separates the fronts.

    Args:
        reference_reports_dir: Path to directory containing dev_*.json reference reports.
        output_path: Optional path to save JSON validation summary.
        nli_scorer: Optional custom NLI scorer (defaults to mock DeBERTa if None).

    Returns:
        Summary dict of evaluation on dev reference reports.
    """
    from perspectivetrace.provenance.nli import DeBERTaNLIScorer

    if nli_scorer is None:
        nli_scorer = DeBERTaNLIScorer(use_mock=True)

    projector = StanceAffinityProjector(nli_scorer=nli_scorer)
    ref_dir = Path(reference_reports_dir)
    report_files = sorted(ref_dir.glob("dev_*.json"))

    evaluated_reports: List[Dict[str, Any]] = []
    gold_divergence_scores: List[float] = []
    merged_divergence_scores: List[float] = []

    for r_file in report_files:
        with open(r_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        report = PerspectiveReport.model_validate(data)

        # Build synthetic bundle using the statements as passages
        hits_by_part: Dict[str, List[RetrievalHit]] = {}
        for front in report.fronts:
            items = front.proposals if front.proposals else front.reactions
            passages = [
                Passage(
                    passage_id=f"SYN-{front.partition_id}-{i}",
                    doc_id=f"DOC-{front.partition_id}-{i}",
                    partition_id=front.partition_id,
                    topic_id=report.report_id,
                    title=f"{front.stance_label} Source",
                    text=it.statement,
                    char_start=0,
                    char_end=len(it.statement),
                    source="synthetic_dev_fixture",
                )
                for i, it in enumerate(items)
            ]
            hits_by_part[front.partition_id] = [
                RetrievalHit(passage=p, score=1.0, rank=idx + 1, retriever="dense")
                for idx, p in enumerate(passages)
            ]

        bundle = RetrievalBundle(
            query=report.query_topic,
            hits_by_partition=hits_by_part,
            pooled_hits=[h for hits in hits_by_part.values() for h in hits],
            retriever="dense",
            k_per_partition=max((len(h) for h in hits_by_part.values()), default=0),
            corpus_version="dev_reference_corpus",
            index_version="dev_dense_v1",
            token_budget=1000,
            retrieval_latency_ms=1.5,
        )

        # 1. Evaluate Gold Distinct Report
        gold_div = projector.evaluate_report(report, bundle)
        gold_divergence_scores.append(gold_div.mean_divergence)

        # 2. Evaluate Synthetic Neutral-Merged Report (B2 style: both fronts share neutral statement)
        merged_fronts = []
        for front in report.fronts:
            merged_fronts.append(
                Front(
                    front_id=front.front_id,
                    partition_id=front.partition_id,
                    stance_label=front.stance_label,
                    reactions=[
                        front.reactions[0].model_copy(
                            update={"statement": "Both sides agree that balanced reform requires fiscal caution and oversight."}
                        )
                    ] if front.reactions else [],
                    proposals=[],
                    proposal_status="no_proposal_found_in_retrieved_evidence",
                )
            )
        merged_report = report.model_copy(update={"fronts": merged_fronts})
        merged_div = projector.evaluate_report(merged_report, bundle)
        merged_divergence_scores.append(merged_div.mean_divergence)

        evaluated_reports.append({
            "report_id": report.report_id,
            "topic": report.query_topic,
            "gold_mean_divergence": gold_div.mean_divergence,
            "gold_is_distinct": gold_div.is_distinct,
            "merged_mean_divergence": merged_div.mean_divergence,
            "merged_is_distinct": merged_div.is_distinct,
            "framing_balance_delta": gold_div.framing_balance_delta,
        })

    use_mock = getattr(nli_scorer, "use_mock", None)
    nli_backend = "unknown" if use_mock is None else ("mock" if use_mock else "model")

    summary = {
        "nli_backend": nli_backend,
        "num_reports_evaluated": len(evaluated_reports),
        "mean_gold_divergence": round(float(np.mean(gold_divergence_scores)), 4) if gold_divergence_scores else 0.0,
        "mean_merged_divergence": round(float(np.mean(merged_divergence_scores)), 4) if merged_divergence_scores else 0.0,
        "divergence_margin": round(float(np.mean(gold_divergence_scores) - np.mean(merged_divergence_scores)), 4) if gold_divergence_scores else 0.0,
        "threshold": projector.divergence_threshold,
        "reports": evaluated_reports,
    }

    if output_path:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with open(out_p, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

    return summary