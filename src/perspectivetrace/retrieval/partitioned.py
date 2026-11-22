"""Stance-partitioned retrieval (proposal Eq. 1) and the pooled baseline (Aaditya).

Partitioned: R(q) = {Top-k(q, C_1), ..., Top-k(q, C_m)}. Each partition gets at most
`k_per_partition` hits and at most token_budget / m evidence tokens.
Pooled (B1 and ablation A1): one index over the union, at most k_per_partition * m hits and the
same total token budget, so no system gets more evidence than another.
Ranking inside an index: Reciprocal Rank Fusion of BM25 and dense ranks (or one of them alone).
"""
from __future__ import annotations

from typing import Callable, Literal

from perspectivetrace.retrieval.bm25_index import BM25Index
from perspectivetrace.retrieval.dense_index import DenseIndex, Encoder
from perspectivetrace.schemas import Passage, RetrievalBundle, RetrievalHit

Mode = Literal["hybrid", "bm25", "dense"]
POOLED = "pooled"


def word_count(text: str) -> int:
    return len(text.split())


def rrf(rankings: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    scores: dict[str, float] = {}
    for ranking in rankings:
        for r, pid in enumerate(ranking, start=1):
            scores[pid] = scores.get(pid, 0.0) + 1.0 / (k + r)
    return sorted(scores.items(), key=lambda x: (-x[1], x[0]))


def pack(ranked: list[tuple[str, float]], passages: dict[str, Passage], max_hits: int, budget: int,
         counter: Callable[[str], int]) -> tuple[list[tuple[str, float]], int, bool]:
    """Take hits in rank order up to max_hits and the token budget.

    Returns (kept, tokens_used, truncated). truncated=True means a hit inside the first
    max_hits was dropped because it did not fit the budget.
    """
    kept, used = [], 0
    for pid, s in ranked:
        if len(kept) >= max_hits:
            return kept, used, False
        n = counter(passages[pid].text)
        if used + n > budget:
            return kept, used, True
        kept.append((pid, s))
        used += n
    return kept, used, False


class Retriever:
    def __init__(self, passages: list[Passage], encoder: Encoder | None,
                 bm25: dict[str, BM25Index], dense: dict[str, DenseIndex], *,
                 k_per_partition: int = 3, token_budget: int = 2400, rrf_k: int = 60,
                 n_candidates: int = 50, corpus_version: str = "unfrozen", index_version: str = "unfrozen",
                 counter: Callable[[str], int] = word_count):
        self.passages = {p.passage_id: p for p in passages}
        self.encoder, self.bm25, self.dense = encoder, bm25, dense
        self.k, self.budget, self.rrf_k, self.n_candidates = k_per_partition, token_budget, rrf_k, n_candidates
        self.corpus_version, self.index_version, self.counter = corpus_version, index_version, counter

    @property
    def partitions(self) -> list[str]:
        return sorted(k for k in self.bm25 if k != POOLED)

    def rank(self, query: str, index_key: str, mode: Mode = "hybrid") -> list[tuple[str, float]]:
        bm = [pid for pid, _ in self.bm25[index_key].search(query, self.n_candidates)] if mode != "dense" else []
        dn: list[str] = []
        if mode != "bm25":
            if self.encoder is None or index_key not in self.dense:
                raise RuntimeError("dense/hybrid retrieval needs an encoder and dense indexes (run embed + build-indexes)")
            qv = self.encoder.encode_queries([query])[0]
            dn = [pid for pid, _ in self.dense[index_key].search(qv, self.n_candidates)]
        if mode == "bm25":
            return [(pid, 1.0 / (self.rrf_k + r)) for r, pid in enumerate(bm, 1)]
        if mode == "dense":
            return [(pid, 1.0 / (self.rrf_k + r)) for r, pid in enumerate(dn, 1)]
        return rrf([bm, dn], self.rrf_k)

    def _hits(self, kept: list[tuple[str, float]], mode: Mode) -> list[RetrievalHit]:
        return [RetrievalHit(passage=self.passages[pid], score=s, rank=r, retriever=mode)
                for r, (pid, s) in enumerate(kept, 1)]

    def _bundle(self, query: str) -> RetrievalBundle:
        return RetrievalBundle(query=query, corpus_version=self.corpus_version, index_version=self.index_version,
                               k_per_partition=self.k, token_budget=self.budget)

    def retrieve_partitioned(self, query: str, mode: Mode = "hybrid",
                             token_budget: int | None = None) -> RetrievalBundle:
        budget = self.budget if token_budget is None else token_budget
        b = self._bundle(query)
        b.token_budget = budget
        per = budget // len(self.partitions)
        for c in self.partitions:
            kept, used, trunc = pack(self.rank(query, c, mode), self.passages, self.k, per, self.counter)
            b.hits_by_partition[c] = self._hits(kept, mode)
            b.actual_tokens += used
            b.truncated = b.truncated or trunc
        return b

    def retrieve_pooled(self, query: str, mode: Mode = "hybrid",
                        token_budget: int | None = None) -> RetrievalBundle:
        budget = self.budget if token_budget is None else token_budget
        b = self._bundle(query)
        b.token_budget = budget
        kept, used, trunc = pack(self.rank(query, POOLED, mode), self.passages,
                                 self.k * len(self.partitions), budget, self.counter)
        b.hits_by_partition[POOLED] = self._hits(kept, mode)
        b.actual_tokens, b.truncated = used, trunc
        return b

    def retrieve(self, query: str, stance: str | None, token_budget: int, mode: Mode = "hybrid") -> list[RetrievalHit]:
        """Tool interface for the agents: one partition (or pooled when stance is None)."""
        key = POOLED if stance is None else stance
        max_hits = self.k * (len(self.partitions) if stance is None else 1)
        kept, _, _ = pack(self.rank(query, key, mode), self.passages, max_hits, token_budget, self.counter)
        return self._hits(kept, mode)
