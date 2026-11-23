"""Provenance, Attribution & Stance Conflict Verification Engine.

Stage 3 & 4 implementations for PerspectiveTrace (Atharva Chauhan):
- Suffix-array exact n-gram matching (OLMoTrace adaptation)
- Semantic Stance Conflict Score via DeBERTa-v3-large NLI (TraceAlign adaptation)
- Lexical SCS in BCI form with Dirichlet-smoothed query-likelihood LM (Extra E1)
- Neutral framing balance check
- FLAN-T5 teacher-forced cross-attention token alignment
"""

from .suffix_array import SuffixArrayProvenanceIndex, ExactSpanMatch
from .scs import compute_scs, compute_lexical_scs, check_neutral_framing, SCSResult, FramingBalanceResult
from .nli import DeBERTaNLIScorer
from .cross_attention import CrossAttentionAligner, ALIGNMENT_BOOST_FACTOR
from .paraphrase import ParaphraseVerifier, MockDenseEncoder, split_sentences_with_offsets
from .calibration import CALIBRATION_50_PAIRS, run_paraphrase_calibration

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
]
