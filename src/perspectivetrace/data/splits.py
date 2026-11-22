"""Train/dev/test split exactly as the MultiOpEd authors make it, plus query selection.

utils.load_csv in CogComp/MultiOpEd builds a list of question pairs in file order, shuffles it
with random.Random(4), and takes the first 70% as train, the next 10% as dev, the rest as test.
random.shuffle's permutation depends only on the list length and the seed, so shuffling our
list of pair ids the same way reproduces their split.

Topic groups: MultiOpEd has no topic column. `draft_topic_group` assigns a draft group by
keywords; a person must review the drafted CSV before the queries are frozen.
"""
from __future__ import annotations

import csv
import random
import re
from collections import defaultdict

TOPIC_KEYWORDS = {
    "politics": r"elect|vote|trump|biden|democrat|republican|congress|senate|impeach|president|court|supreme|filibuster|gerrymander|campaign|party|governor",
    "economy": r"tax|wage|econom|trade|tariff|job|debt|budget|stimulus|bank|minimum|inflation|market|business|loan|subsid|price|spending",
    "health": r"health|covid|vaccin|virus|pandemic|mask|drug|abortion|medic|hospital|obamacare|lockdown|opioid|insurance",
    "environment": r"climate|environment|energy|oil|gas|carbon|green|emission|coal|fracking|pipeline|nuclear|weather|wildfire",
    "technology": r"tech|internet|facebook|twitter|google|social media|ai\b|data|privacy|online|5g|crypto|amazon|app\b|tiktok",
    "education": r"school|college|student|teacher|universit|education|campus|tuition|loan forgiveness",
}


def official_split(n_pairs: int, seed: int = 4) -> dict[str, list[int]]:
    order = list(range(n_pairs))
    random.Random(seed).shuffle(order)
    train_len, dev_len = n_pairs * 7 // 10, n_pairs * 8 // 10
    return {"train": order[:train_len], "dev": order[train_len:dev_len], "test": order[dev_len:]}


def draft_topic_group(query: str) -> str:
    q = query.lower()
    for group, pattern in TOPIC_KEYWORDS.items():
        if re.search(pattern, q):
            return group
    return "other"


def select_queries(queries: dict[str, str], usable: set[str], split: dict[str, list[int]],
                   n_test: int = 30, n_dev: int = 10, per_group: int = 5, seed: int = 2026) -> list[dict]:
    """queries: query_id -> text. usable: query_ids with both editorials present.

    Picks `per_group` test queries from each of the six topic groups (official test split),
    and `n_dev` dev queries from the official dev split. Duplicate question texts are skipped.
    """
    rng = random.Random(seed)
    seen_text: set[str] = set()

    def ids(part: str) -> list[str]:
        out = []
        for i in split[part]:
            qid = f"MOE-{i:04d}"
            t = queries.get(qid, "").strip().lower()
            if qid in usable and t and t not in seen_text:
                out.append(qid)
        return out

    by_group: dict[str, list[str]] = defaultdict(list)
    for qid in ids("test"):
        by_group[draft_topic_group(queries[qid])].append(qid)
    rows: list[dict] = []
    groups = [g for g in TOPIC_KEYWORDS]
    for g in groups:
        pool = sorted(by_group.get(g, []))
        rng.shuffle(pool)
        for qid in pool[:per_group]:
            seen_text.add(queries[qid].strip().lower())
            rows.append({"query_id": qid, "split": "test", "draft_group": g, "query": queries[qid]})
    # top up from "other" if a group is short, so there are always n_test test queries
    spare = sorted(set(ids("test")) - {r["query_id"] for r in rows})
    rng.shuffle(spare)
    while len([r for r in rows if r["split"] == "test"]) < n_test and spare:
        qid = spare.pop()
        rows.append({"query_id": qid, "split": "test", "draft_group": draft_topic_group(queries[qid]), "query": queries[qid]})
    dev_pool = sorted(ids("dev"))
    rng.shuffle(dev_pool)
    for qid in dev_pool[:n_dev]:
        rows.append({"query_id": qid, "split": "dev", "draft_group": draft_topic_group(queries[qid]), "query": queries[qid]})
    return rows


def write_query_csv(rows: list[dict], path: str) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["query_id", "split", "draft_group", "final_group", "keep", "query"])
        w.writeheader()
        for r in rows:
            w.writerow({**r, "final_group": "", "keep": ""})
