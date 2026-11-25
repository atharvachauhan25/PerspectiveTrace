"""Freeze the 30 held-out + 10 dev evaluation questions from MultiOpEd (Gate G1, matrix row 20).

Every question is a real MultiOpEd question pair from the authors' official split (seed 4):
held-out questions come only from the official TEST split, dev questions only from DEV.
Both editorials must be present (not "N/A", not a duplicate). Topic groups were drafted with
an LLM and must be checked by two team members before this file is treated as frozen.

Run:  python scripts/freeze_queries.py      (needs data/processed from `cli ingest`)
Writes artifacts/manifests/queries.json and prints its SHA-256.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

# Six groups. The official test split has only one education question (affirmative action), so
# education is folded into "society" (rights, guns, immigration, education); disclose in the paper.
HELD_OUT = {
    "politics":    ["0021", "0536", "0345", "0868", "0710"],
    "economy":     ["0568", "0747", "0854", "0415", "0592"],
    "health":      ["0693", "0250", "0838", "0424", "0399"],
    "environment": ["0440", "1359", "0158", "1049", "1001"],
    "technology":  ["0822", "1277", "0808", "1240", "1298"],
    "society":     ["0882", "0338", "1012", "0392", "0940"],
}
DEV = {
    "environment": ["0355"],
    "health":      ["0272", "0011"],
    "economy":     ["0247", "0352"],
    "society":     ["0999", "0319"],
    "technology":  ["0730", "0361"],
    "politics":    ["0244"],
}
REFERENCE_REPORT_DEV = ["MOE-0355", "MOE-0272", "MOE-0247", "MOE-0730", "MOE-0999"]


def main() -> int:
    proc, man = Path("data/processed"), Path("artifacts/manifests")
    split = json.loads((man / "official_split_multioped.json").read_text(encoding="utf-8"))
    docs = [json.loads(line) for line in open(proc / "documents.jsonl", encoding="utf-8")]
    gold = {g["doc_id"]: g for g in map(json.loads, open(proc / "gold_multioped.jsonl", encoding="utf-8"))}
    have = Counter(d["topic_id"] for d in docs)
    question = {d["topic_id"]: d["title"] for d in docs}

    def entry(num: str, group: str, part: str) -> dict:
        tid = f"MOE-{num}"
        if tid not in split[part]:
            raise SystemExit(f"{tid} is not in the official {part} split")
        if have.get(tid) != 2:
            raise SystemExit(f"{tid} does not have both editorials in the corpus")
        e = {"query_id": tid, "topic_id": tid, "query": question[tid], "split": part, "group": group,
             "gold_doc_ids": {"A": f"{tid}-A", "B": f"{tid}-B"}}
        if part == "dev":  # dev only: gold one-line perspectives as a prompt-design aid
            e["opposing_stances"] = {"A": gold[f"{tid}-A"]["perspective"], "B": gold[f"{tid}-B"]["perspective"]}
            e["has_reference_report"] = tid in REFERENCE_REPORT_DEV
        return e

    held = [entry(n, g, "test") for g, ns in HELD_OUT.items() for n in ns]
    dev = [entry(n, g, "dev") for g, ns in DEV.items() for n in ns]
    ids = [e["topic_id"] for e in held + dev]
    assert len(held) == 30 and len(dev) == 10 and len(set(ids)) == 40
    out = {
        "description": "Frozen evaluation questions: 30 held-out (official MultiOpEd test split) + 10 dev "
                       "(official dev split). Partitions are issue-relative: A = argues yes to the question, "
                       "B = argues no. Groups drafted by an LLM, checked by two team members.",
        "version": "2.0-multioped",
        "source": "CogComp/MultiOpEd data/MultiOpEd.csv (SHA-1 154970e842cf257390d26fd9f86a84efde9be089), "
                  "official split seed 4 (artifacts/manifests/official_split_multioped.json)",
        "selection_rules": [
            "contested public-policy questions only (no entertainment, sports or celebrity questions)",
            "both editorials present: no 'N/A' articles, no duplicates",
            "at most one question per news story, and no dev question shares a story with a held-out question",
            "education merged into society: the official test split has only one education question",
        ],
        "review": {"groups_checked_by": [], "frozen_on": None},
        "dev_queries": dev,
        "held_out_queries": held,
    }
    path = man / "queries.json"
    path.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {path}: {len(held)} held-out, {len(dev)} dev")
    print("sha256:", hashlib.sha256(path.read_bytes()).hexdigest())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
