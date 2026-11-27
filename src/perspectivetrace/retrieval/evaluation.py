"""Retrieval evaluation shared by `eval-retrieval` and scripts/run_retrieval_suite.py (Aaditya).

Gold: for a question, a passage in partition P is relevant if it comes from the question's own
article in P (MultiOpEd: its A and B editorials; NeuS: its L, C and R articles).

Per query we record:
  recall@k / nDCG@k per partition  - is the question's own article in the top k of that partition?
  stance_balance (partitioned, pooled) - min/max of hits per partition in the evidence bundle
  all_sides_covered (pooled) - does the pooled bundle contain at least one hit from every partition?
  own_article_coverage (pooled) - share of the question's own articles that the pooled bundle reaches
Aggregates carry 95% percentile-bootstrap intervals over queries, and partitioned vs pooled
balance gets a paired sign-flip permutation test (queries are the unit).
"""
from __future__ import annotations

import math
import random
import statistics
from collections import Counter, defaultdict
from typing import Any

from perspectivetrace.retrieval.partitioned import POOLED, Retriever


def ndcg(rels: list[int], k: int) -> float:
    dcg = sum(rel / math.log2(i + 2) for i, rel in enumerate(rels[:k]))
    ideal = sum(1 / math.log2(i + 2) for i in range(min(k, max(sum(rels), 1))))
    return dcg / ideal


def bootstrap_ci(values: list[float], n: int = 2000, seed: int = 0) -> list[float]:
    if not values:
        return [float("nan"), float("nan")]
    rng = random.Random(seed)
    m = len(values)
    means = sorted(statistics.fmean(rng.choices(values, k=m)) for _ in range(n))
    return [round(means[int(0.025 * n)], 3), round(means[int(0.975 * n) - 1], 3)]


def paired_permutation_p(a: list[float], b: list[float], n: int = 10000, seed: int = 0) -> float:
    """Two-sided p-value for mean(a - b) == 0 by random sign flips of the paired differences."""
    diffs = [x - y for x, y in zip(a, b)]
    if not diffs or all(d == 0 for d in diffs):
        return 1.0
    obs = abs(statistics.fmean(diffs))
    rng = random.Random(seed)
    hits = sum(abs(statistics.fmean([d if rng.random() < 0.5 else -d for d in diffs])) >= obs - 1e-12
               for _ in range(n))
    return round((hits + 1) / (n + 1), 4)


def _balance(bundle, partitions: list[str]) -> tuple[float, bool]:
    cnt = Counter(h.passage.partition_id for hs in bundle.hits_by_partition.values() for h in hs)
    vals = [cnt.get(p, 0) for p in partitions]
    return (min(vals) / max(vals) if max(vals) else 0.0), all(v > 0 for v in vals)


def evaluate_queries(ret: Retriever, queries: list[dict[str, Any]], mode: str, k: int) -> list[dict[str, Any]]:
    """One row per query. Each query dict needs query_id, query and (optionally) gold_doc_ids/group."""
    rows = []
    for q in queries:
        gold = q.get("gold_doc_ids") or {p: f"{q['query_id']}-{p}" for p in ret.partitions}
        rec, nd = [], []
        for part in ret.partitions:
            if part not in gold:
                continue
            # passage-level ranking, a passage is relevant if it comes from the gold article
            # (same definition as the dev tables of 22 Nov, so dev and test numbers compare)
            ranked = [ret.passages[pid].doc_id for pid, _ in ret.rank(q["query"], part, mode)][:k]
            rels = [int(d == gold[part]) for d in ranked]
            rec.append(int(any(rels)))
            nd.append(ndcg(rels, k))
        part_b = ret.retrieve_partitioned(q["query"], mode)
        pool_b = ret.retrieve_pooled(q["query"], mode)
        bal_part, _ = _balance(part_b, ret.partitions)
        bal_pool, all_pool = _balance(pool_b, ret.partitions)
        pooled_docs = {h.passage.doc_id for h in pool_b.hits_by_partition[POOLED]}
        own = [d for p, d in gold.items() if p in ret.partitions]
        rows.append({
            "query_id": q["query_id"], "group": q.get("group", "all"),
            "recall": statistics.fmean(rec) if rec else 0.0, "ndcg": statistics.fmean(nd) if nd else 0.0,
            "balance_partitioned": bal_part, "balance_pooled": bal_pool,
            "all_sides_pooled": int(all_pool),
            "own_coverage_pooled": sum(d in pooled_docs for d in own) / len(own) if own else 0.0,
            "tokens_partitioned": part_b.actual_tokens, "tokens_pooled": pool_b.actual_tokens,
        })
    return rows


METRICS = ["recall", "ndcg", "balance_partitioned", "balance_pooled", "all_sides_pooled", "own_coverage_pooled"]


def summarise(rows: list[dict[str, Any]], k: int) -> dict[str, Any]:
    out: dict[str, Any] = {"n_queries": len(rows)}
    names = {"recall": f"recall@{k}_per_partition", "ndcg": f"ndcg@{k}_per_partition",
             "balance_partitioned": "stance_balance_partitioned", "balance_pooled": "stance_balance_pooled",
             "all_sides_pooled": "pooled_all_sides_covered", "own_coverage_pooled": "pooled_own_editorial_coverage"}
    for m in METRICS:
        vals = [r[m] for r in rows]
        out[names[m]] = round(statistics.fmean(vals), 3) if vals else None
        out[names[m] + "_ci95"] = bootstrap_ci(vals)
    out["balance_partitioned_vs_pooled_p"] = paired_permutation_p(
        [r["balance_partitioned"] for r in rows], [r["balance_pooled"] for r in rows])
    out["mean_tokens_partitioned"] = round(statistics.fmean(r["tokens_partitioned"] for r in rows), 1) if rows else None
    out["mean_tokens_pooled"] = round(statistics.fmean(r["tokens_pooled"] for r in rows), 1) if rows else None
    by_group: dict[str, list] = defaultdict(list)
    for r in rows:
        by_group[r["group"]].append(r)
    out["by_group"] = {g: {"n": len(rs), names["recall"]: round(statistics.fmean(x["recall"] for x in rs), 3),
                           "stance_balance_pooled": round(statistics.fmean(x["balance_pooled"] for x in rs), 3)}
                       for g, rs in sorted(by_group.items())}
    return out
