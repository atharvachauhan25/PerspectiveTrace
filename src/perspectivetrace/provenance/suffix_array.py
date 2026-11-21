"""Suffix-Array Exact Span Provenance Index (OLMoTrace Adaptation).

Adapts the generalized suffix-array exact n-gram matching mechanism from
Ai2's OLMoTrace (Liu et al., 2025) and TraceAlign's TRACEINDEX (Das et al., 2025)
to evaluate inference-time token-level provenance over retrieved documents.

Key guarantees:
1. Exact integer token indexing via pydivsufsort.
2. Unique document boundary sentinels preventing cross-document bleed.
3. Precise [char_start, char_end] character offset recovery for UI highlighting.
4. Longest-prefix binary search with maximal span sweeping (n >= 6).
5. Stopword-only rarity filtering so common phrases do not count as evidence.
"""

from __future__ import annotations
import re
from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional, Set, Any
import numpy as np
import pydivsufsort

from perspectivetrace.schemas import Passage, ProvenanceTrace


DEFAULT_STOPWORDS: Set[str] = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and",
    "any", "are", "aren't", "as", "at", "be", "because", "been", "before", "being",
    "below", "between", "both", "but", "by", "can't", "cannot", "could", "couldn't",
    "did", "didn't", "do", "does", "doesn't", "doing", "don't", "down", "during",
    "each", "few", "for", "from", "further", "had", "hadn't", "has", "hasn't",
    "have", "haven't", "having", "he", "he'd", "he'll", "he's", "her", "here",
    "here's", "hers", "herself", "him", "himself", "his", "how", "how's", "i",
    "i'd", "i'll", "i'm", "i've", "if", "in", "into", "is", "isn't", "it", "it's",
    "its", "itself", "let's", "me", "more", "most", "mustn't", "my", "myself",
    "no", "nor", "not", "of", "off", "on", "once", "only", "or", "other", "ought",
    "our", "ours", "ourselves", "out", "over", "own", "same", "shan't", "she",
    "she'd", "she'll", "she's", "should", "shouldn't", "so", "some", "such",
    "than", "that", "that's", "the", "their", "theirs", "them", "themselves",
    "then", "there", "there's", "these", "they", "they'd", "they'll", "they're",
    "they've", "this", "those", "through", "to", "too", "under", "until", "up",
    "very", "was", "wasn't", "we", "we'd", "we'll", "we're", "we've", "were",
    "weren't", "what", "what's", "when", "when's", "where", "where's", "which",
    "while", "who", "who's", "whom", "why", "why's", "with", "won't", "would",
    "wouldn't", "you", "you'd", "you'll", "you're", "you've", "your", "yours",
    "yourself", "yourselves"
}


@dataclass
class ExactSpanMatch:
    """A maximal verbatim span match in a source passage."""
    claim_span: str
    source_id: str
    source_partition: str
    source_title: str
    char_offset: Tuple[int, int]  # [char_start, char_end] in the source passage
    token_count: int
    is_all_stopwords: bool = False


class SuffixArrayProvenanceIndex:
    """Dynamically builds a suffix-array index over retrieved passages."""

    def __init__(self, passages: List[Passage], min_ngram: int = 6):
        self.passages = passages
        self.min_ngram = min_ngram
        self.vocab: Dict[str, int] = {}
        self.inv_vocab: Dict[int, str] = {}
        self.token_corpus: List[int] = []
        
        # Mapping from index in token_corpus to (Passage, char_start, char_end)
        self.token_to_passage_map: List[Optional[Tuple[Passage, int, int]]] = []
        self.suffix_array: Optional[np.ndarray] = None
        
        # Unique separator sentinel ID
        self.sep_token_id = 1
        self.vocab["<SEP>"] = self.sep_token_id
        self.inv_vocab[self.sep_token_id] = "<SEP>"
        self.next_token_id = 2
        
        self._build_index()

    def _tokenize_with_offsets(self, text: str) -> List[Tuple[str, int, int]]:
        tokens = []
        for match in re.finditer(r"\w+|[^\w\s]", text, re.UNICODE):
            tokens.append((match.group(0).lower(), match.start(), match.end()))
        return tokens

    def _get_or_create_token_id(self, token: str) -> int:
        if token not in self.vocab:
            self.vocab[token] = self.next_token_id
            self.inv_vocab[self.next_token_id] = token
            self.next_token_id += 1
        return self.vocab[token]

    def _build_index(self) -> None:
        self.token_corpus = []
        self.token_to_passage_map = []

        for p in self.passages:
            tokens = self._tokenize_with_offsets(p.text)
            for tok_str, start_c, end_c in tokens:
                t_id = self._get_or_create_token_id(tok_str)
                self.token_corpus.append(t_id)
                self.token_to_passage_map.append((p, start_c, end_c))
            
            # Append document separator
            self.token_corpus.append(self.sep_token_id)
            self.token_to_passage_map.append(None)

        if not self.token_corpus:
            self.suffix_array = np.array([], dtype=np.int32)
            return

        corpus_np = np.array(self.token_corpus, dtype=np.int32)
        self.suffix_array = pydivsufsort.divsufsort(corpus_np)

    def _find_longest_prefix(self, q_tokens: List[int]) -> Tuple[int, int]:
        """Binary searches the suffix array for the longest prefix match."""
        if self.suffix_array is None or len(self.suffix_array) == 0 or not q_tokens:
            return 0, -1

        low = 0
        high = len(self.suffix_array) - 1
        best_len = 0
        best_corpus_pos = -1

        while low <= high:
            mid = (low + high) // 2
            pos = int(self.suffix_array[mid])
            corpus_len = len(self.token_corpus)
            cmp = 0
            cur_len = 0
            
            for i in range(len(q_tokens)):
                if pos + i >= corpus_len:
                    cmp = -1
                    break
                c_tok = self.token_corpus[pos + i]
                q_tok = q_tokens[i]
                
                if c_tok == self.sep_token_id:
                    cmp = -1
                    break
                if c_tok < q_tok:
                    cmp = -1
                    break
                elif c_tok > q_tok:
                    cmp = 1
                    break
                else:
                    cur_len += 1

            if cur_len > best_len:
                best_len = cur_len
                best_corpus_pos = pos

            if cmp < 0:
                low = mid + 1
            elif cmp > 0:
                high = mid - 1
            else:
                return cur_len, pos

        return best_len, best_corpus_pos

    def find_all_matches(self, claim: str, target_partition: Optional[str] = None) -> List[ExactSpanMatch]:
        """Finds all maximal verbatim matches (n >= min_ngram) in the claim."""
        claim_tokens_with_offsets = self._tokenize_with_offsets(claim)
        if not claim_tokens_with_offsets:
            return []

        q_tokens = [self.vocab.get(tok, -1) for tok, _, _ in claim_tokens_with_offsets]
        n_tokens = len(q_tokens)
        matches: List[ExactSpanMatch] = []
        
        i = 0
        while i < n_tokens:
            sub_q = q_tokens[i:]
            best_len, best_pos = self._find_longest_prefix(sub_q)
            
            if best_len >= self.min_ngram and best_pos != -1:
                start_p_info = self.token_to_passage_map[best_pos]
                end_p_info = self.token_to_passage_map[best_pos + best_len - 1]
                
                if start_p_info and end_p_info:
                    p, start_c, _ = start_p_info
                    _, _, end_c = end_p_info
                    
                    claim_start_c = claim_tokens_with_offsets[i][1]
                    claim_end_c = claim_tokens_with_offsets[i + best_len - 1][2]
                    claim_span_text = claim[claim_start_c:claim_end_c]
                    
                    matched_tok_strings = [tok for tok, _, _ in claim_tokens_with_offsets[i:i + best_len]]
                    is_all_stop = all(t in DEFAULT_STOPWORDS for t in matched_tok_strings)
                    
                    partition_name = getattr(p, "partition_id", getattr(p, "stance", "A"))
                    p_id = getattr(p, "passage_id", getattr(p, "doc_id", "DOC"))
                    
                    if target_partition is None or partition_name == target_partition:
                        matches.append(ExactSpanMatch(
                            claim_span=claim_span_text,
                            source_id=p_id,
                            source_partition=partition_name,
                            source_title=p.title,
                            char_offset=(start_c, end_c),
                            token_count=best_len,
                            is_all_stopwords=is_all_stop
                        ))
                    
                    i += max(1, best_len)
                    continue

            i += 1

        return [m for m in matches if not m.is_all_stopwords]

    def evaluate_claim_provenance(self, claim: str, target_partition: str) -> ProvenanceTrace:
        """Labels a claim as VERBATIM or UNGROUNDED."""
        matches = self.find_all_matches(claim, target_partition=target_partition)
        if matches:
            best_match = max(matches, key=lambda m: m.token_count)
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
        
        return ProvenanceTrace(
            claim_span=claim,
            provenance_type="UNGROUNDED",
            source_id=None,
            char_offset=None,
            ngram_len=0
        )
