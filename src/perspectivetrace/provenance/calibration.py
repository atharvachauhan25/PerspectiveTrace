"""Paraphrase Calibration Dataset & Empirical Threshold Tuning Engine.

Implements Stage 3 Paraphrase Calibration (Row 8 of Completeness Matrix):
1. Evaluates 50 curated claim/evidence pairs across authentic paraphrases,
   contradictions/negations, numerical modifications, and hallucinated claims.
2. Computes empirical distribution of cosine similarities, DeBERTa NLI entailment,
   and FLAN-T5 cross-attention coverage.
3. Evaluates the fixed thresholds (cosine >= 0.82, NLI >= 0.50, attention coverage >= 0.40) and,
   via `sweep_thresholds`, searches a grid for the best-F1 cutoffs on the benchmark.
4. Saves full evaluation results and metric summaries to artifacts/tables/paraphrase_calibration.json.

NOTE: by default the scorers are the deterministic MOCK backends, so reported metrics describe the
mocks, not DeBERTa / BGE / FLAN-T5. Pass real backends to `run_paraphrase_calibration` to calibrate
for real. The summary records which backends were used under "backends".
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np

from perspectivetrace.schemas import Passage, ProvenanceTrace
from perspectivetrace.provenance.cross_attention import CrossAttentionAligner
from perspectivetrace.provenance.nli import DeBERTaNLIScorer
from perspectivetrace.provenance.paraphrase import (
    ParaphraseVerifier,
    MockDenseEncoder,
    detect_factoid_mismatch,
)


# Curated 50-pair benchmark dataset for Gate G1 calibration
CALIBRATION_50_PAIRS: List[Dict[str, Any]] = [
    # Category 1: Authentic Paraphrases (Ground Truth: True) - 25 pairs
    {
        "pair_id": "CALIB-01",
        "category": "lexical_paraphrase",
        "source": "Eliminating fuel subsidies will reduce federal debt expenditure by 1.8% annually across five years.",
        "claim": "Ending fuel subsidies is projected to cut federal deficit spending by 1.8% each year over five years.",
        "ground_truth_paraphrase": True
    },
    {
        "pair_id": "CALIB-02",
        "category": "syntactic_paraphrase",
        "source": "Targeted fuel price caps protect vulnerable low-income households from sharp inflationary shocks.",
        "claim": "Vulnerable families are sheltered from abrupt price spikes through targeted caps on fuel.",
        "ground_truth_paraphrase": True
    },
    {
        "pair_id": "CALIB-03",
        "category": "lexical_paraphrase",
        "source": "Carbon taxes incentivize manufacturing industries to adopt energy-efficient production methods.",
        "claim": "Imposing a carbon tax encourages factories to transition toward energy-efficient operational models.",
        "ground_truth_paraphrase": True
    },
    {
        "pair_id": "CALIB-04",
        "category": "syntactic_paraphrase",
        "source": "Nuclear power provides reliable baseline clean energy with minimal lifecycle emissions.",
        "claim": "Clean baseload power with negligible lifetime carbon output is delivered by nuclear reactors.",
        "ground_truth_paraphrase": True
    },
    {
        "pair_id": "CALIB-05",
        "category": "lexical_paraphrase",
        "source": "Universal basic income reduces administrative overhead by consolidating disjointed welfare programs.",
        "claim": "Consolidating fragmented welfare programs through a universal basic income streamlines government bureaucracy.",
        "ground_truth_paraphrase": True
    },
    {
        "pair_id": "CALIB-06",
        "category": "lexical_paraphrase",
        "source": "Rent control policies frequently reduce long-term capital investment in multi-family residential maintenance.",
        "claim": "Municipal rent caps often discourage property owners from investing in ongoing apartment upkeep.",
        "ground_truth_paraphrase": True
    },
    {
        "pair_id": "CALIB-07",
        "category": "syntactic_paraphrase",
        "source": "Congestion pricing successfully lowered downtown traffic volume by 14% during peak transit hours.",
        "claim": "During peak rush hours, downtown vehicular volume dropped by 14% following the introduction of congestion tolls.",
        "ground_truth_paraphrase": True
    },
    {
        "pair_id": "CALIB-08",
        "category": "lexical_paraphrase",
        "source": "Algorithmic pricing systems in online retail can exacerbate price volatility during supply shortages.",
        "claim": "Automated e-commerce pricing models tend to intensify price fluctuations when inventory levels decline.",
        "ground_truth_paraphrase": True
    },
    {
        "pair_id": "CALIB-09",
        "category": "lexical_paraphrase",
        "source": "Independent contractor classification grants gig workers scheduling autonomy and operational flexibility.",
        "claim": "Freelance classification affords platform workers valuable flexibility and control over work schedules.",
        "ground_truth_paraphrase": True
    },
    {
        "pair_id": "CALIB-10",
        "category": "syntactic_paraphrase",
        "source": "Student debt cancellation stimulates consumer spending and accelerates first-time home purchases among young graduates.",
        "claim": "Young college graduates purchase homes sooner and spend more in local economies once educational loans are forgiven.",
        "ground_truth_paraphrase": True
    },
    {
        "pair_id": "CALIB-11",
        "category": "lexical_paraphrase",
        "source": "Strict zoning regulations limit housing supply expansion in high-demand urban centers.",
        "claim": "Rigid municipal zoning ordinances constrain the construction of new housing in desirable metropolitan neighborhoods.",
        "ground_truth_paraphrase": True
    },
    {
        "pair_id": "CALIB-12",
        "category": "syntactic_paraphrase",
        "source": "Broadband infrastructure investments in rural communities boost local entrepreneurship and agricultural productivity.",
        "claim": "Local farming and regional commerce expand significantly when high-speed internet reaches rural districts.",
        "ground_truth_paraphrase": True
    },
    {
        "pair_id": "CALIB-13",
        "category": "lexical_paraphrase",
        "source": "Decentralized solar grids increase regional energy resilience during severe climatic occurrences.",
        "claim": "Distributed rooftop solar arrays strengthen local grid stability during extreme meteorological disruptions.",
        "ground_truth_paraphrase": True
    },
    {
        "pair_id": "CALIB-14",
        "category": "syntactic_paraphrase",
        "source": "Automated border scanning systems accelerated cargo processing speeds while sustaining strict compliance standards.",
        "claim": "Freight processing times shortened through automated customs screening without compromising regulatory adherence.",
        "ground_truth_paraphrase": True
    },
    {
        "pair_id": "CALIB-15",
        "category": "lexical_paraphrase",
        "source": "Telehealth coverage expansions improved behavioral healthcare access for historically underserved rural populations.",
        "claim": "Broadening virtual care reimbursement facilitated mental health consultations for remote communities.",
        "ground_truth_paraphrase": True
    },
    {
        "pair_id": "CALIB-16",
        "category": "lexical_paraphrase",
        "source": "Corporate tax rate reductions stimulated private domestic capital reinvestment in manufacturing equipment.",
        "claim": "Lower corporate tax burdens spurred domestic business spending on industrial machinery.",
        "ground_truth_paraphrase": True
    },
    {
        "pair_id": "CALIB-17",
        "category": "syntactic_paraphrase",
        "source": "Mandatory paid family leave policies increase maternal postpartum labor market retention rates.",
        "claim": "Mothers remain in the formal workforce at higher rates after childbirth under statutory family leave programs.",
        "ground_truth_paraphrase": True
    },
    {
        "pair_id": "CALIB-18",
        "category": "lexical_paraphrase",
        "source": "Water desalination facilities mitigate severe coastal drought risks but consume considerable electrical power.",
        "claim": "Desalination plants alleviate chronic municipal water shortages though they require substantial energy inputs.",
        "ground_truth_paraphrase": True
    },
    {
        "pair_id": "CALIB-19",
        "category": "syntactic_paraphrase",
        "source": "Public transportation subsidies decrease single-occupancy vehicle travel in dense urban corridors.",
        "claim": "Commuters drive private cars less frequently in busy downtown corridors when public transit fares are subsidized.",
        "ground_truth_paraphrase": True
    },
    {
        "pair_id": "CALIB-20",
        "category": "lexical_paraphrase",
        "source": "Deposit return legislation noticeably improved beverage container recycling rates across participating states.",
        "claim": "Mandatory bottle refund laws led to demonstrable increases in container recovery and recycling efficiency.",
        "ground_truth_paraphrase": True
    },
    {
        "pair_id": "CALIB-21",
        "category": "lexical_paraphrase",
        "source": "Early childhood education programs yield positive long-term socioeconomic dividends for disadvantaged students.",
        "claim": "Investments in preschool education produce enduring social and career benefits for underprivileged children.",
        "ground_truth_paraphrase": True
    },
    {
        "pair_id": "CALIB-22",
        "category": "syntactic_paraphrase",
        "source": "Agricultural nutrient runoff limits prevent toxic algae blooms in regional freshwater reservoirs.",
        "claim": "Toxic algal growth in municipal lakes is curtailed when agricultural fertilizer discharge is strictly bounded.",
        "ground_truth_paraphrase": True
    },
    {
        "pair_id": "CALIB-23",
        "category": "lexical_paraphrase",
        "source": "Minimum wage increases lifted low-wage workers above statutory poverty thresholds without causing aggregate employment contraction.",
        "claim": "Raising the base wage elevated earnings for low-income staff without triggering widespread job losses.",
        "ground_truth_paraphrase": True
    },
    {
        "pair_id": "CALIB-24",
        "category": "syntactic_paraphrase",
        "source": "Port automation initiatives reduced container vessel turnaround delays during peak maritime freight periods.",
        "claim": "Cargo ships experienced shorter berthing delays during high-volume shipping months after port terminal cranes were automated.",
        "ground_truth_paraphrase": True
    },
    {
        "pair_id": "CALIB-25",
        "category": "lexical_paraphrase",
        "source": "Comprehensive digital privacy regulations enhance consumer control over personal biometric data processing.",
        "claim": "Robust data protection statutes empower citizens with greater oversight over how private biometric identifiers are utilized.",
        "ground_truth_paraphrase": True
    },

    # Category 2: Inversions & Contradictions (High Cosine, Low/Zero NLI) - 10 pairs
    {
        "pair_id": "CALIB-26",
        "category": "contradiction_inversion",
        "source": "Eliminating fuel subsidies will reduce federal debt expenditure by 1.8% annually across five years.",
        "claim": "Eliminating fuel subsidies will substantially increase federal debt expenditure across five years.",
        "ground_truth_paraphrase": False
    },
    {
        "pair_id": "CALIB-27",
        "category": "contradiction_inversion",
        "source": "Targeted fuel price caps protect vulnerable low-income households from sharp inflationary shocks.",
        "claim": "Targeted fuel price caps severely harm vulnerable low-income households during inflationary shocks.",
        "ground_truth_paraphrase": False
    },
    {
        "pair_id": "CALIB-28",
        "category": "contradiction_inversion",
        "source": "Carbon taxes incentivize manufacturing industries to adopt energy-efficient production methods.",
        "claim": "Carbon taxes completely prevent manufacturing industries from adopting energy-efficient production methods.",
        "ground_truth_paraphrase": False
    },
    {
        "pair_id": "CALIB-29",
        "category": "contradiction_inversion",
        "source": "Nuclear power provides reliable baseline clean energy with minimal lifecycle emissions.",
        "claim": "Nuclear energy generators produce the highest carbon emissions among modern power stations.",
        "ground_truth_paraphrase": False
    },
    {
        "pair_id": "CALIB-30",
        "category": "contradiction_inversion",
        "source": "Universal basic income reduces administrative overhead by consolidating disjointed welfare programs.",
        "claim": "Universal basic income vastly expands administrative bureaucracy and welfare overhead.",
        "ground_truth_paraphrase": False
    },
    {
        "pair_id": "CALIB-31",
        "category": "contradiction_inversion",
        "source": "Rent control policies frequently reduce long-term capital investment in multi-family residential maintenance.",
        "claim": "Rent control mandates dramatically accelerate private landlord investment in apartment renovations.",
        "ground_truth_paraphrase": False
    },
    {
        "pair_id": "CALIB-32",
        "category": "contradiction_inversion",
        "source": "Congestion pricing successfully lowered downtown traffic volume by 14% during peak transit hours.",
        "claim": "Congestion pricing led to a 14% surge in downtown peak hour vehicle traffic.",
        "ground_truth_paraphrase": False
    },
    {
        "pair_id": "CALIB-33",
        "category": "contradiction_inversion",
        "source": "Independent contractor classification grants gig workers scheduling autonomy and operational flexibility.",
        "claim": "Independent contractor classification strips gig workers of all autonomy over working hours.",
        "ground_truth_paraphrase": False
    },
    {
        "pair_id": "CALIB-34",
        "category": "contradiction_inversion",
        "source": "Early childhood education programs yield positive long-term socioeconomic dividends for disadvantaged students.",
        "claim": "Early childhood education causes adverse educational and economic outcomes for disadvantaged students.",
        "ground_truth_paraphrase": False
    },
    {
        "pair_id": "CALIB-35",
        "category": "contradiction_inversion",
        "source": "Decentralized solar grids increase regional energy resilience during severe climatic occurrences.",
        "claim": "Decentralized solar infrastructure cripples regional energy security when severe storms hit.",
        "ground_truth_paraphrase": False
    },

    # Category 3: Numerical & Entity Hallucinations (FACTOID Failures) - 8 pairs
    {
        "pair_id": "CALIB-36",
        "category": "numerical_hallucination",
        "source": "Congestion pricing successfully lowered downtown traffic volume by 14% during peak transit hours.",
        "claim": "Congestion pricing successfully lowered downtown traffic volume by 65% during peak transit hours.",
        "ground_truth_paraphrase": False
    },
    {
        "pair_id": "CALIB-37",
        "category": "numerical_hallucination",
        "source": "Eliminating fuel subsidies will reduce federal debt expenditure by 1.8% annually across five years.",
        "claim": "Eliminating fuel subsidies will reduce federal debt expenditure by 28.5% over the upcoming decade.",
        "ground_truth_paraphrase": False
    },
    {
        "pair_id": "CALIB-38",
        "category": "entity_hallucination",
        "source": "The European Union enacted strict antitrust guidelines against algorithmic price collusions.",
        "claim": "The Japanese Ministry of Finance enacted strict antitrust guidelines against algorithmic price collusions.",
        "ground_truth_paraphrase": False
    },
    {
        "pair_id": "CALIB-39",
        "category": "numerical_hallucination",
        "source": "The solar feed-in tariff was reduced by 3.5 cents per kilowatt-hour starting in November.",
        "claim": "The solar feed-in tariff was reduced by 18.2 cents per kilowatt-hour starting in November.",
        "ground_truth_paraphrase": False
    },
    {
        "pair_id": "CALIB-40",
        "category": "date_hallucination",
        "source": "Federal clean water standards for heavy industrial runoff were codified in October 1994.",
        "claim": "Federal clean water standards for heavy industrial runoff were enacted in March 2021.",
        "ground_truth_paraphrase": False
    },
    {
        "pair_id": "CALIB-41",
        "category": "numerical_hallucination",
        "source": "The state housing fund approved 450 affordable rental units across three metropolitan districts.",
        "claim": "The state housing fund authorized 12,000 affordable rental units across three metropolitan districts.",
        "ground_truth_paraphrase": False
    },
    {
        "pair_id": "CALIB-42",
        "category": "entity_hallucination",
        "source": "The Department of Transportation allocated emergency logistics grants to rail freight carriers.",
        "claim": "The Environmental Protection Agency allocated emergency logistics grants to rail freight carriers.",
        "ground_truth_paraphrase": False
    },
    {
        "pair_id": "CALIB-43",
        "category": "numerical_hallucination",
        "source": "The regional pilot program enrolled 1,200 participants across four suburban municipalities.",
        "claim": "The regional pilot program enrolled 85,000 participants across four suburban municipalities.",
        "ground_truth_paraphrase": False
    },

    # Category 4: Completely Ungrounded / Distant Topic Claims - 7 pairs
    {
        "pair_id": "CALIB-44",
        "category": "ungrounded_topic",
        "source": "Eliminating fuel subsidies will reduce federal debt expenditure by 1.8% annually across five years.",
        "claim": "Deep-sea robotic exploration revealed novel bioluminescent marine organisms in the Mariana Trench.",
        "ground_truth_paraphrase": False
    },
    {
        "pair_id": "CALIB-45",
        "category": "ungrounded_topic",
        "source": "Targeted fuel price caps protect vulnerable low-income households from sharp inflationary shocks.",
        "claim": "Astronomers observed an ultra-dense pulsar emitting periodic gamma radiation in the Andromeda galaxy.",
        "ground_truth_paraphrase": False
    },
    {
        "pair_id": "CALIB-46",
        "category": "ungrounded_topic",
        "source": "Carbon taxes incentivize manufacturing industries to adopt energy-efficient production methods.",
        "claim": "Renaissance oil painting techniques emphasized multiple translucent glazing layers over gypsum primer.",
        "ground_truth_paraphrase": False
    },
    {
        "pair_id": "CALIB-47",
        "category": "ungrounded_topic",
        "source": "Nuclear power provides reliable baseline clean energy with minimal lifecycle emissions.",
        "claim": "Bacteriophage therapies show promising clinical efficacy against antibiotic-resistant hospital pathogens.",
        "ground_truth_paraphrase": False
    },
    {
        "pair_id": "CALIB-48",
        "category": "ungrounded_topic",
        "source": "Universal basic income reduces administrative overhead by consolidating disjointed welfare programs.",
        "claim": "Geological surveys identified substantial lithium deposits beneath the Atacama salt flats.",
        "ground_truth_paraphrase": False
    },
    {
        "pair_id": "CALIB-49",
        "category": "ungrounded_topic",
        "source": "Rent control policies frequently reduce long-term capital investment in multi-family residential maintenance.",
        "claim": "Quantum key distribution protocols offer theoretical protection against eavesdropping in optical fiber networks.",
        "ground_truth_paraphrase": False
    },
    {
        "pair_id": "CALIB-50",
        "category": "ungrounded_topic",
        "source": "Congestion pricing successfully lowered downtown traffic volume by 14% during peak transit hours.",
        "claim": "Archaeological excavations at Pompeii uncovered pristine carbonized scrolls in a domestic library.",
        "ground_truth_paraphrase": False
    }
]


def score_pairs(
    pairs: List[Dict[str, Any]],
    encoder: Optional[Any] = None,
    nli_scorer: Optional[DeBERTaNLIScorer] = None,
    aligner: Optional[CrossAttentionAligner] = None,
) -> List[Dict[str, Any]]:
    """Computes the raw feature scores for every pair once (so thresholds can be swept cheaply)."""
    encoder = encoder or MockDenseEncoder()
    nli_scorer = nli_scorer or DeBERTaNLIScorer(use_mock=True)
    aligner = aligner or CrossAttentionAligner(use_mock=True)

    scored: List[Dict[str, Any]] = []
    for item in pairs:
        src, claim = item["source"], item["claim"]
        vecs = encoder.encode_passages([claim, src])
        if hasattr(encoder, "compute_similarity"):
            cos_sim = float(encoder.compute_similarity(vecs[0], vecs[1]))
        else:
            cos_sim = float(
                np.dot(vecs[0], vecs[1]) / ((np.linalg.norm(vecs[0]) * np.linalg.norm(vecs[1])) + 1e-12)
            )
        scored.append({
            "pair_id": item["pair_id"],
            "category": item["category"],
            "ground_truth": bool(item["ground_truth_paraphrase"]),
            "cosine_sim": cos_sim,
            "nli_entailment_prob": float(nli_scorer.predict_entailment(premise=src, hypothesis=claim)),
            "attention_coverage": float(aligner.compute_alignment_coverage(evidence_text=src, claim_text=claim)),
            # Same rule ParaphraseVerifier applies in production
            "factoid_flags": detect_factoid_mismatch(src, claim),
        })
    return scored


def _classify(rec: Dict[str, Any], cos_t: float, nli_t: float, cov_t: float) -> bool:
    return (
        rec["cosine_sim"] >= cos_t
        and rec["nli_entailment_prob"] >= nli_t
        and rec["attention_coverage"] >= cov_t
        and not rec["factoid_flags"]
    )


def _metrics(scored: List[Dict[str, Any]], cos_t: float, nli_t: float, cov_t: float) -> Dict[str, Any]:
    tp = fp = tn = fn = 0
    for r in scored:
        pred, gold = _classify(r, cos_t, nli_t, cov_t), r["ground_truth"]
        tp += pred and gold
        fp += pred and not gold
        tn += (not pred) and (not gold)
        fn += (not pred) and gold
    total = len(scored)
    acc = (tp + tn) / total if total else 0.0
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * prec * rec) / (prec + rec) if (prec + rec) else 0.0
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn, "accuracy": acc, "precision": prec, "recall": rec, "f1": f1}


def sweep_thresholds(
    scored: List[Dict[str, Any]],
    cos_grid: Optional[List[float]] = None,
    nli_grid: Optional[List[float]] = None,
    cov_grid: Optional[List[float]] = None,
    top_k: int = 5,
) -> List[Dict[str, Any]]:
    """Grid-searches (cosine, NLI, coverage) cutoffs ranked by F1, then precision (grounding errors are costly).

    Caveat: tuning and reporting on the same 50 pairs is optimistic; hold out pairs before trusting the numbers.
    """
    cos_grid = cos_grid or [round(x, 2) for x in np.arange(0.50, 0.96, 0.02)]
    nli_grid = nli_grid or [round(x, 2) for x in np.arange(0.30, 0.91, 0.05)]
    cov_grid = cov_grid or [round(x, 2) for x in np.arange(0.10, 0.61, 0.05)]

    results = []
    for ct in cos_grid:
        for nt in nli_grid:
            for vt in cov_grid:
                m = _metrics(scored, ct, nt, vt)
                results.append({
                    "cosine_cutoff": float(ct), "nli_cutoff": float(nt), "coverage_cutoff": float(vt),
                    **{k: (int(v) if k in ("tp", "fp", "tn", "fn") else float(v)) for k, v in m.items()},
                })
    results.sort(key=lambda r: (-r["f1"], -r["precision"]))
    return results[:top_k]


def run_paraphrase_calibration(
    pairs: Optional[List[Dict[str, Any]]] = None,
    cos_threshold: float = 0.82,
    nli_threshold: float = 0.50,
    coverage_threshold: float = 0.40,
    output_table_path: Optional[str | Path] = None,
    encoder: Optional[Any] = None,
    nli_scorer: Optional[DeBERTaNLIScorer] = None,
    aligner: Optional[CrossAttentionAligner] = None,
) -> Dict[str, Any]:
    """Evaluates the given thresholds across the benchmark and computes classification metrics.

    Backends default to the deterministic mocks; pass real ones to calibrate for production.
    """
    data = CALIBRATION_50_PAIRS if pairs is None else pairs
    encoder = encoder or MockDenseEncoder()
    nli_scorer = nli_scorer or DeBERTaNLIScorer(use_mock=True)
    aligner = aligner or CrossAttentionAligner(use_mock=True)

    scored = score_pairs(data, encoder, nli_scorer, aligner)
    m = _metrics(scored, cos_threshold, nli_threshold, coverage_threshold)

    evaluated_records = []
    for r in scored:
        pred, gold = _classify(r, cos_threshold, nli_threshold, coverage_threshold), r["ground_truth"]
        status = ("TP" if gold else "FP") if pred else ("FN" if gold else "TN")
        evaluated_records.append({
            "pair_id": r["pair_id"],
            "category": r["category"],
            "ground_truth": gold,
            "predicted": pred,
            "status": status,
            "cosine_sim": round(r["cosine_sim"], 4),
            "nli_entailment_prob": round(r["nli_entailment_prob"], 4),
            "attention_coverage": round(r["attention_coverage"], 4),
            "num_mismatch": "numeric_mismatch" in r["factoid_flags"],
            "factoid_flags": r["factoid_flags"],
        })

    summary = {
        "benchmark_size": len(data),
        "true_positives": m["tp"],
        "false_positives": m["fp"],
        "true_negatives": m["tn"],
        "false_negatives": m["fn"],
        "accuracy": round(m["accuracy"], 4),
        "precision": round(m["precision"], 4),
        "recall": round(m["recall"], 4),
        "f1_score": round(m["f1"], 4),
        "calibrated_thresholds": {
            "cosine_cutoff": cos_threshold,
            "nli_entailment_cutoff": nli_threshold,
            "cross_attention_coverage_cutoff": coverage_threshold
        },
        "backends": {
            "encoder_is_mock": isinstance(encoder, MockDenseEncoder),
            "nli_is_mock": bool(getattr(nli_scorer, "use_mock", False)),
            "aligner_is_mock": bool(getattr(aligner, "use_mock", False)),
        },
        "records": evaluated_records
    }

    if output_table_path:
        out_p = Path(output_table_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with open(out_p, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

    return summary