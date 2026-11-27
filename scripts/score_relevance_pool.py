"""Score the pooled relevance judgments (Aaditya; plan row 26).

    uv run --no-sync python scripts/score_relevance_pool.py

Reads the two filled sheets from scripts/build_relevance_pool.py and the pool manifest. Reports
agreement (exact, Cohen's kappa on relevant yes/no, linearly weighted kappa on 0/1/2), then for
each system the mean precision of its bundle (share of passages judged relevant >= 1), mean graded
gain and nDCG of the bundle. A passage's grade is the mean of the two annotators' grades; items
the annotators split on 2-vs-0 are listed for adjudication. Writes
artifacts/tables/relevance_pool_scores.json.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

from perspectivetrace.retrieval.evaluation import bootstrap_ci

ANN = Path("artifacts/annotation")


def read_sheet(path: Path) -> dict[tuple[str, str], int]:
    out = {}
    with open(path, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            v = (r.get("relevance") or "").strip()
            if v not in {"0", "1", "2"}:
                raise SystemExit(f"{path.name} {r['item_id']}: relevance must be 0, 1 or 2, got {v!r}")
            out[(r["query_id"], r["passage_id"])] = int(v)
    return out


def kappa(a: list[int], b: list[int], cats: list[int], weighted: bool = False) -> float:
    n = len(a)
    if n == 0:
        return float("nan")
    w = (lambda i, j: abs(i - j) / (len(cats) - 1)) if weighted else (lambda i, j: float(i != j))
    obs = sum(w(x, y) for x, y in zip(a, b)) / n
    pa = {c: a.count(c) / n for c in cats}
    pb = {c: b.count(c) / n for c in cats}
    exp = sum(pa[i] * pb[j] * w(i, j) for i in cats for j in cats)
    return 1.0 if exp == 0 else round(1 - obs / exp, 3)


def ndcg_bundle(grades: list[float], all_grades: list[float]) -> float:
    dcg = sum(g / math.log2(i + 2) for i, g in enumerate(grades))
    ideal = sorted(all_grades, reverse=True)[: len(grades)]
    idcg = sum(g / math.log2(i + 2) for i, g in enumerate(ideal))
    return dcg / idcg if idcg else 0.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", default="artifacts/manifests/relevance_pool.json")
    args = ap.parse_args()
    pool = json.loads(Path(args.pool).read_text(encoding="utf-8"))
    s1, s2 = read_sheet(ANN / "relevance_annotator_1.csv"), read_sheet(ANN / "relevance_annotator_2.csv")
    if set(s1) != set(s2):
        raise SystemExit("the two sheets cover different items; rebuild them from the same pool")
    keys = sorted(s1)
    a, b = [s1[x] for x in keys], [s2[x] for x in keys]
    grade = {x: (s1[x] + s2[x]) / 2 for x in keys}
    agreement = {
        "n_items": len(keys), "exact_agreement": round(sum(x == y for x, y in zip(a, b)) / len(keys), 3),
        "kappa_relevant_yes_no": kappa([int(x >= 1) for x in a], [int(y >= 1) for y in b], [0, 1]),
        "kappa_linear_weighted_0_1_2": kappa(a, b, [0, 1, 2], weighted=True),
        "to_adjudicate_2_vs_0": [{"query_id": q, "passage_id": p} for (q, p) in keys if abs(s1[(q, p)] - s2[(q, p)]) == 2],
    }
    per_sys: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for qid, systems in pool["systems_by_query"].items():
        all_g = [grade[(qid, p)] for p in {p for ids in systems.values() for p in ids}]
        for sid, ids in systems.items():
            g = [grade[(qid, p)] for p in ids]
            per_sys[sid]["precision"].append(sum(x >= 1 for x in g) / len(g) if g else 0.0)
            per_sys[sid]["mean_gain"].append(statistics.fmean(g) if g else 0.0)
            per_sys[sid]["ndcg"].append(ndcg_bundle(g, all_g))
    systems = {sid: {m: {"mean": round(statistics.fmean(v), 3), "ci95": bootstrap_ci(v)} for m, v in ms.items()}
               for sid, ms in sorted(per_sys.items())}
    res = {"pool": args.pool, "agreement": agreement, "systems": systems,
           "note": "grade = mean of the two annotators (0-2); precision = share of bundle passages with grade >= 1"}
    out = Path("artifacts/tables/relevance_pool_scores.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(agreement, indent=2))
    for sid, ms in systems.items():
        print(f"{sid:22s} precision={ms['precision']['mean']:.3f} nDCG={ms['ndcg']['mean']:.3f}")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
