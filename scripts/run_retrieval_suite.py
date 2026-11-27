"""Final retrieval table T2 (Aaditya): every mode x k on the frozen questions, one command.

    uv run --no-sync python scripts/run_retrieval_suite.py --split test                   # MultiOpEd, 30 held-out
    uv run --no-sync python scripts/run_retrieval_suite.py --split test --dataset neus    # NeuS L/C/R, E5
    uv run --no-sync python scripts/run_retrieval_suite.py --split test --encoder e5 --modes dense   # E4

Writes one JSON per (mode, k) to artifacts/tables/ (same format as `eval-retrieval`, with per-query
rows) plus a combined table T2_retrieval_<dataset>_<encoder>_<split>.{json,md}. The held-out split
is meant to be run once, after config.yaml is frozen; the combined table records the config hash
and git revision so the run can be matched to the code.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from perspectivetrace.config import compute_config_hash, load_config
from perspectivetrace.corpus_cli import (DATASETS, MODES, default_mode, default_queries_path, load_queries,
                                         load_retriever, run_eval, table_name)
from perspectivetrace.run_logger import get_git_revision

FROZEN = {"multioped": "artifacts/manifests/queries.json", "neus": "artifacts/manifests/queries_neus.json"}


def markdown(rows: list[dict], meta: dict) -> str:
    lines = [f"# T2 retrieval: {meta['dataset']} {meta['split']} ({meta['n_queries']} questions, encoder {meta['encoder']})",
             "",
             f"Partitions: {', '.join(meta['partitions'])}. k_per_partition={meta['k_per_partition']}, "
             f"evidence budget={meta['token_budget']} words, same for partitioned and pooled. "
             f"Default mode in config: **{meta['default_mode']}**. Config SHA-256 `{meta['config_sha256'][:12]}`, "
             f"git `{meta['git_revision']}`.",
             "",
             "Recall/nDCG: is the question's own article in the top k of each partition (mean over partitions "
             "and questions). Balance: min/max hits per partition in the evidence bundle (1 = even). "
             "All sides: share of questions whose pooled bundle has at least one hit from every partition. "
             "[a, b] = 95% bootstrap interval over questions; p = paired sign-flip test, partitioned vs pooled balance.",
             "",
             "| mode | k | recall@k | nDCG@k | balance partitioned | balance pooled | p | pooled all sides | pooled own-article coverage |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(rows, key=lambda x: (MODES.index(x["mode"]), x["k"])):
        k = r["k"]

        def cell(key: str) -> str:
            lo, hi = r[key + "_ci95"]
            return f"{r[key]:.3f} [{lo:.2f}, {hi:.2f}]"
        lines.append(f"| {r['mode']} | {k} | {cell(f'recall@{k}_per_partition')} | {cell(f'ndcg@{k}_per_partition')} | "
                     f"{cell('stance_balance_partitioned')} | {cell('stance_balance_pooled')} | "
                     f"{r['balance_partitioned_vs_pooled_p']} | {cell('pooled_all_sides_covered')} | "
                     f"{cell('pooled_own_editorial_coverage')} |")
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--dataset", default="multioped", choices=DATASETS)
    ap.add_argument("--split", default="test", choices=["dev", "test"])
    ap.add_argument("--encoder", default="bge")
    ap.add_argument("--modes", nargs="+", default=list(MODES), choices=MODES)
    ap.add_argument("--ks", nargs="+", type=int, default=[3, 8])
    ap.add_argument("--queries", default=None, help="default: the frozen manifest for the dataset")
    args = ap.parse_args()

    cfg = load_config(args.config)
    qfile = Path(args.queries or FROZEN[args.dataset])
    if not qfile.exists():
        qfile = default_queries_path(cfg, args.dataset)
    queries = load_queries(qfile, args.split)
    if not queries:
        raise SystemExit(f"no {args.split} queries in {qfile}")
    ret = load_retriever(cfg, args.encoder, any(m != "bm25" for m in args.modes), args.dataset)
    out = Path(cfg["paths"]["artifacts_dir"]) / "tables"
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    for mode in args.modes:
        for k in args.ks:
            res = run_eval(cfg, ret, queries, dataset=args.dataset, split=args.split, mode=mode,
                           encoder=args.encoder, k=k, queries_file=str(qfile))
            (out / table_name(args.dataset, args.split, mode, args.encoder, k, qfile.suffix == ".json")).write_text(
                json.dumps(res, indent=2), encoding="utf-8")
            rows.append({x: v for x, v in res.items() if x != "per_query"})
            print(f"{mode:6s} k={k}: recall={res[f'recall@{k}_per_partition']:.3f} "
                  f"balance pooled={res['stance_balance_pooled']:.3f} (partitioned {res['stance_balance_partitioned']:.3f})")

    meta = {"dataset": args.dataset, "split": args.split, "encoder": args.encoder, "n_queries": len(queries),
            "partitions": ret.partitions, "k_per_partition": ret.k, "token_budget": ret.budget,
            "default_mode": default_mode(cfg), "queries_file": str(qfile).replace("\\", "/"),
            "config_sha256": compute_config_hash(cfg), "git_revision": get_git_revision(),
            "corpus_version": ret.corpus_version, "index_version": ret.index_version}
    stem = f"T2_retrieval_{args.dataset}_{args.encoder}_{args.split}"
    (out / f"{stem}.json").write_text(json.dumps({**meta, "rows": rows}, indent=2), encoding="utf-8")
    (out / f"{stem}.md").write_text(markdown(rows, meta), encoding="utf-8")
    print(f"wrote {out / stem}.json and .md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
