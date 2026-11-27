"""Pooled relevance judgments for the evidence bundles (Aaditya; plan row 26, TREC-style pooling).

The automatic gold (the question's own article) misses relevant passages from *other* articles on
the same issue. This script pools every passage that any system put in front of the generator
(partitioned and pooled bundles, for each retrieval mode) on the frozen held-out questions, and
writes one blind sheet per annotator: rows shuffled, no system, rank, score or partition shown.

    uv run --no-sync python scripts/build_relevance_pool.py                    # 30 MultiOpEd held-out
    uv run --no-sync python scripts/build_relevance_pool.py --n-queries 15     # smaller pool

Each annotator fills `relevance` with 2 / 1 / 0 (rules in artifacts/annotation/RELEVANCE_GUIDE.md),
then scripts/score_relevance_pool.py computes agreement and per-system precision and nDCG.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

from perspectivetrace.config import load_config
from perspectivetrace.corpus_cli import MODES, load_queries, load_retriever
from perspectivetrace.retrieval.partitioned import POOLED

OUT = Path("artifacts/annotation")
HEADER = ["item_id", "query_id", "question", "passage_id", "passage", "relevance", "note"]  # blind: no system/rank/score


def systems_for(ret, query: str, modes: list[str]) -> dict[str, list[str]]:
    """system id -> passage ids in bundle order."""
    out = {}
    for mode in modes:
        part = ret.retrieve_partitioned(query, mode)
        out[f"partitioned_{mode}"] = [h.passage.passage_id for p in ret.partitions for h in part.hits_by_partition[p]]
        pool = ret.retrieve_pooled(query, mode)
        out[f"pooled_{mode}"] = [h.passage.passage_id for h in pool.hits_by_partition[POOLED]]
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--queries", default="artifacts/manifests/queries.json")
    ap.add_argument("--split", default="test", choices=["dev", "test"])
    ap.add_argument("--encoder", default="bge")
    ap.add_argument("--modes", nargs="+", default=list(MODES), choices=MODES)
    ap.add_argument("--n-queries", type=int, default=None, help="first N questions of the manifest (default all)")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--force", action="store_true", help="overwrite sheets that already have labels")
    args = ap.parse_args()

    cfg = load_config(args.config)
    queries = load_queries(args.queries, args.split)[: args.n_queries]
    ret = load_retriever(cfg, args.encoder, any(m != "bm25" for m in args.modes))
    pool, items = {}, []
    for q in queries:
        systems = systems_for(ret, q["query"], args.modes)
        pool[q["query_id"]] = systems
        for pid in sorted({p for ids in systems.values() for p in ids}):
            items.append((q, ret.passages[pid]))

    sheets = [OUT / "relevance_annotator_1.csv", OUT / "relevance_annotator_2.csv"]
    for path in sheets:
        if path.exists() and not args.force:
            with open(path, encoding="utf-8-sig") as f:
                if any((r.get("relevance") or "").strip() for r in csv.DictReader(f)):
                    raise SystemExit(f"{path} already has labels; pass --force to overwrite")
    OUT.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    for i, path in enumerate(sheets):
        order = items[:]
        rng.shuffle(order)                         # different order per annotator
        with open(path, "w", newline="", encoding="utf-8-sig") as f:   # utf-8-sig: opens cleanly in Excel
            w = csv.writer(f)
            w.writerow(HEADER)
            for j, (q, p) in enumerate(order):
                w.writerow([f"REL-{i + 1}-{j:04d}", q["query_id"], q["query"], p.passage_id, p.text, "", ""])
    manifest = {
        "description": "Pooled relevance judgments: union of every passage any system put in an evidence bundle.",
        "queries_file": args.queries, "split": args.split, "encoder": args.encoder, "modes": args.modes,
        "k_per_partition": ret.k, "token_budget": ret.budget, "corpus_version": ret.corpus_version,
        "n_queries": len(queries), "n_items": len(items), "systems_by_query": pool,
    }
    (Path(cfg["corpus"]["manifests_dir"]) / "relevance_pool.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"{len(items)} passages to judge for {len(queries)} questions "
          f"(~{len(items) * 20 // 60} min per annotator at 20 s each). Sheets: {', '.join(map(str, sheets))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
