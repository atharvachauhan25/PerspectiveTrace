"""Paraphrase Grounding & Provenance Verification Engine.

Adapts Stage 3 of PerspectiveTrace (Proposal §4.3 & Completeness Matrix Row 8):
1. Evaluates candidate claims against retrieved same-partition passages.
2. Checks exact span match (n >= 6) via SuffixArrayProvenanceIndex -> VERBATIM.
3. If not verbatim, evaluates candidate sentence-level paraphrases:
   a. Dense / semantic cosine similarity against candidate source sentences (>= 0.82).
   b. DeBERTa-v3-large NLI entailment probability P(Entailment | source -> claim) (>= 0.50).
   c. FLAN-T5 teacher-forced cross-attention token alignment coverage (>= 0.40).
4. If all calibration criteria pass -> PARAPHRASE with recovered source_id and offsets.
5. Otherwise -> UNGROUNDED.
"""

from __future__ import annotations

import re
import zlib
from typing import Any, Callable, List, Optional, Tuple
import numpy as np

from perspectivetrace.schemas import Passage, ProvenanceTrace
from perspectivetrace.provenance.cross_attention import CrossAttentionAligner, ALIGNMENT_BOOST_FACTOR
from perspectivetrace.provenance.nli import DeBERTaNLIScorer
from perspectivetrace.provenance.suffix_array import SuffixArrayProvenanceIndex


def split_sentences_with_offsets(text: str) -> List[Tuple[str, int, int]]:
    """Splits a passage text into sentence chunks with [char_start, char_end] offsets."""
    sentences: List[Tuple[str, int, int]] = []
    start = 0
    for match in re.finditer(r"[.!?]+(?:\s+|$)", text):
        end = match.start() + len(match.group(0).rstrip())
        chunk = text[start:end].strip()
        if chunk:
            c_start = text.find(chunk, start, end)
            sentences.append((chunk, c_start, c_start + len(chunk)))
        start = match.end()
    
    tail = text[start:].strip()
    if tail:
        c_start = text.find(tail, start)
        sentences.append((tail, c_start, c_start + len(tail)))
        
    return sentences or [(text, 0, len(text))]


def compute_dense_cosine(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """Computes cosine similarity between two 1D embedding vectors."""
    norm_a = np.linalg.norm(vec_a) + 1e-12
    norm_b = np.linalg.norm(vec_b) + 1e-12
    return float(np.dot(vec_a, vec_b) / (norm_a * norm_b))


_NUM_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")
_CAP_RE = re.compile(r"\b[A-Z][A-Za-z]+\b")


def _extract_numbers(text: str) -> set:
    """Numeric values with thousands separators / % stripped ("1,200" -> "1200", "1.8%" -> "1.8")."""
    return {m.group(0).rstrip(",").replace(",", "") for m in _NUM_RE.finditer(text)}


def _extract_entities(text: str) -> set:
    """Capitalised words that are NOT sentence-initial (cheap proper-noun heuristic), lower-cased."""
    ents = set()
    for m in _CAP_RE.finditer(text):
        prefix = text[: m.start()].rstrip()
        if not prefix or prefix[-1] in ".!?":
            continue
        ents.add(m.group(0).lower())
    return ents


def detect_factoid_mismatch(source: str, claim: str) -> List[str]:
    """Flags FACTOID-style hallucinations: numbers/dates or named entities in the claim absent from the source.

    Single source of truth for both ParaphraseVerifier and the calibration benchmark, so the
    benchmark measures the same decision rule that runs in production.
    """
    flags: List[str] = []
    claim_nums = _extract_numbers(claim)
    if claim_nums and not claim_nums.issubset(_extract_numbers(source)):
        flags.append("numeric_mismatch")
    src_words = set(re.findall(r"\w+", source.lower()))
    for ent in _extract_entities(claim):
        if ent in src_words:
            continue
        if len(ent) >= 5 and any(len(w) >= 5 and w[:5] == ent[:5] for w in src_words):
            continue  # tolerate inflection (e.g. plural / adjectival form)
        flags.append("entity_mismatch")
        break
    return flags


class MockDenseEncoder:
    """Deterministic, CPU-safe embedding encoder simulating BGE-large semantic geometry."""

    def __init__(self, dim: int = 256):
        self.dim = dim

    def _raw_vec(self, text: str) -> np.ndarray:
        words = re.findall(r"\w+", text.lower())
        vec = np.zeros(self.dim, dtype=np.float32)
        if not words:
            return vec
        for w in words:
            stem = w[:4] if len(w) >= 4 else w
            # zlib.crc32 is stable across processes (built-in hash() is salted per run)
            h = zlib.crc32(stem.encode("utf-8"))
            vec[h % self.dim] += 1.0
        norm = np.linalg.norm(vec) + 1e-12
        return vec / norm

    def encode_passages(self, texts: List[str]) -> np.ndarray:
        raw_vecs = np.array([self._raw_vec(t) for t in texts], dtype=np.float32)
        return raw_vecs

    @staticmethod
    def compute_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
        """Projects raw stem dot-product to realistic neural semantic scale [0.0, 1.0]."""
        raw_cos = float(np.dot(vec_a, vec_b))
        if raw_cos <= 0.15:
            return float(max(0.0, raw_cos * 0.8))
        return float(min(1.0, max(0.0, 0.50 + (raw_cos * 0.95))))


class ParaphraseVerifier:
    """Unified Stage 3 provenance verification combining exact n-grams and calibrated paraphrase grounding."""

    def __init__(
        self,
        encoder: Optional[Any] = None,
        nli_scorer: Optional[DeBERTaNLIScorer] = None,
        cross_attention_aligner: Optional[CrossAttentionAligner] = None,
        cos_threshold: float = 0.82,
        nli_threshold: float = 0.50,
        coverage_threshold: float = 0.40,
        min_ngram: int = 6
    ):
        self.encoder = encoder or MockDenseEncoder()
        self.nli_scorer = nli_scorer or DeBERTaNLIScorer(use_mock=True)
        self.aligner = cross_attention_aligner or CrossAttentionAligner(use_mock=True)
        self.cos_threshold = cos_threshold
        self.nli_threshold = nli_threshold
        self.coverage_threshold = coverage_threshold
        self.min_ngram = min_ngram

    def verify_claim(
        self,
        claim: str,
        passages: List[Passage],
        target_partition: Optional[str] = None
    ) -> ProvenanceTrace:
        """Evaluates a claim against retrieved passages following the VERBATIM -> PARAPHRASE -> UNGROUNDED hierarchy."""
        filtered_passages = [
            p for p in passages
            if target_partition is None or getattr(p, "partition_id", getattr(p, "stance", None)) == target_partition
        ]
        # Strict same-partition grounding: never fall back to other partitions' passages,
        # otherwise a claim could be "grounded" in the opposing side's evidence.
        if not filtered_passages:
            return ProvenanceTrace(
                claim_span=claim,
                provenance_type="UNGROUNDED",
                source_id=None,
                char_offset=None,
                ngram_len=0
            )

        # 1. Exact Span Check (n >= min_ngram) via Suffix Array
        sa_index = SuffixArrayProvenanceIndex(passages=filtered_passages, min_ngram=self.min_ngram)
        exact_matches = sa_index.find_all_matches(claim, target_partition=target_partition)
        if exact_matches:
            best_match = max(exact_matches, key=lambda m: m.token_count)
            return ProvenanceTrace(
                claim_span=claim,
                provenance_type="VERBATIM",
                source_id=best_match.source_id,
                source_title=best_match.source_title,
                char_offset=best_match.char_offset,
                ngram_len=best_match.token_count,
                cosine_sim=1.0,
                nli_entailment_prob=1.0,
                attention_coverage=1.0
            )

        # 2. Extract Candidate Sentences across Target Passages
        candidates: List[Tuple[Passage, str, int, int]] = []
        for p in filtered_passages:
            for s_text, s_start, s_end in split_sentences_with_offsets(p.text):
                candidates.append((p, s_text, s_start, s_end))

        if not candidates:
            return ProvenanceTrace(
                claim_span=claim,
                provenance_type="UNGROUNDED",
                source_id=None,
                char_offset=None,
                ngram_len=0
            )

        # 3. Dense Cosine Similarity Candidate Ranking
        texts_to_embed = [claim] + [c[1] for c in candidates]
        embeddings = self.encoder.encode_passages(texts_to_embed)
        claim_vec = embeddings[0]
        candidate_vecs = embeddings[1:]

        if hasattr(self.encoder, "compute_similarity"):
            sims = np.array([self.encoder.compute_similarity(cv, claim_vec) for cv in candidate_vecs], dtype=np.float32)
        else:
            sims = np.dot(candidate_vecs, claim_vec) / (
                (np.linalg.norm(candidate_vecs, axis=-1) * np.linalg.norm(claim_vec)) + 1e-12
            )
        ranked_indices = np.argsort(-sims)
        best_overall_cos = float(sims[int(ranked_indices[0])])

        # 4. Evaluate Top-k Candidates against Calibrated Cutoffs
        best_candidate_trace: Optional[ProvenanceTrace] = None
        best_score = -1.0
        rejected_flags: List[str] = []

        for rank_idx in ranked_indices:
            idx = int(rank_idx)
            cos_score = float(sims[idx])
            
            # Prune candidates failing cosine threshold
            if cos_score < self.cos_threshold:
                break

            passage, sent_text, s_start, s_end = candidates[idx]

            # Reject numeric / date / entity hallucinations before spending NLI + attention compute
            flags = detect_factoid_mismatch(sent_text, claim)
            if flags:
                if not rejected_flags:
                    rejected_flags = flags
                continue

            # Evaluate DeBERTa NLI premise-hypothesis entailment
            nli_prob = float(self.nli_scorer.predict_entailment(premise=sent_text, hypothesis=claim))
            if nli_prob < self.nli_threshold:
                continue

            # Evaluate FLAN-T5 Cross-Attention Token Alignment Coverage
            coverage = float(self.aligner.compute_alignment_coverage(evidence_text=sent_text, claim_text=claim))
            if coverage < self.coverage_threshold:
                continue

            # Composite calibration score
            composite_score = (0.4 * cos_score) + (0.4 * nli_prob) + (0.2 * coverage)
            if composite_score > best_score:
                best_score = composite_score
                best_candidate_trace = ProvenanceTrace(
                    claim_span=claim,
                    provenance_type="PARAPHRASE",
                    source_id=passage.passage_id,
                    source_title=passage.title,
                    char_offset=(s_start, s_end),
                    ngram_len=0,
                    cosine_sim=round(cos_score, 4),
                    nli_entailment_prob=round(nli_prob, 4),
                    attention_coverage=round(coverage, 4)
                )

        if best_candidate_trace is not None:
            return best_candidate_trace

        return ProvenanceTrace(
            claim_span=claim,
            provenance_type="UNGROUNDED",
            source_id=None,
            char_offset=None,
            ngram_len=0,
            cosine_sim=round(best_overall_cos, 4) if len(sims) > 0 else 0.0,
            nli_entailment_prob=0.0,
            attention_coverage=0.0,
            factoid_flags=rejected_flags
        )

    def as_auditor_verifier(self) -> Callable[[str, List[Passage]], Optional[ProvenanceTrace]]:
        """Returns a callable matching the Auditor paraphrase_fn contract:
        (claim, own_passages) -> ProvenanceTrace | None.
        Returns ProvenanceTrace when proven as PARAPHRASE or VERBATIM, otherwise None.
        """
        def _verify(claim: str, own_passages: List[Passage]) -> Optional[ProvenanceTrace]:
            trace = self.verify_claim(claim, own_passages)
            if trace.provenance_type in ("PARAPHRASE", "VERBATIM"):
                return trace
            return None
        return _verify