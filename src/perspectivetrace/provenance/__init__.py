"""Provenance, Attribution & Stance Conflict Verification Engine.

Stage 3 & 4 implementations for PerspectiveTrace:
- Suffix-array exact n-gram matching (OLMoTrace adaptation)
- Semantic Stance Conflict Score via DeBERTa-v3-large NLI (TraceAlign adaptation)
- Lexical SCS in BCI form with Dirichlet-smoothed query-likelihood LM (Extra E1)
- Neutral framing balance check
- FLAN-T5 teacher-forced cross-attention token alignment
- Paraphrase grounding (VERBATIM -> PARAPHRASE -> UNGROUNDED) combining dense cosine,
  NLI entailment, cross-attention coverage and FACTOID-style number/entity checks
- Paraphrase calibration benchmark (50 labelled pairs)
- NLI stance-affinity space and Stance Divergence metric (Delta_div), stance-bleed
  detection and framing balance on PerspectiveReport / RetrievalBundle
"""

from .suffix_array import SuffixArrayProvenanceIndex, ExactSpanMatch
from .scs import compute_scs, compute_lexical_scs, check_neutral_framing, SCSResult, FramingBalanceResult
from .nli import DeBERTaNLIScorer
from .cross_attention import CrossAttentionAligner, ALIGNMENT_BOOST_FACTOR
from .paraphrase import ParaphraseVerifier, MockDenseEncoder, split_sentences_with_offsets
from .calibration import CALIBRATION_50_PAIRS, run_paraphrase_calibration
from .affinity import (
    StanceAffinityProjector,
    StanceAffinityVector,
    StanceDivergenceResult,
    run_dev_divergence_validation,
)

__all__ = [
    "SuffixArrayProvenanceIndex",
    "ExactSpanMatch",
    "compute_scs",
    "compute_lexical_scs",
    "check_neutral_framing",
    "SCSResult",
    "FramingBalanceResult",
    "DeBERTaNLIScorer",
    "CrossAttentionAligner",
    "ALIGNMENT_BOOST_FACTOR",
    "ParaphraseVerifier",
    "MockDenseEncoder",
    "split_sentences_with_offsets",
    "CALIBRATION_50_PAIRS",
    "run_paraphrase_calibration",
    "StanceAffinityProjector",
    "StanceAffinityVector",
    "StanceDivergenceResult",
    "run_dev_divergence_validation",
]