"""NeuS / AllSides loader for the 3-stance protocol (E5, Aaditya).

Source: HLTCHKUST/framing-bias-metric, data/naacl2022_filtered_allsides_article.json
(Lee et al., NAACL 2022, "NeuS: Neutral Multi-News Summarization for Mitigating Framing Bias").
Each record is one AllSides "story": an `issue` headline, a `topic`, a neutral editor-written
`roundup`, and three articles keyed left / center / right.

Label scheme (never merged with MultiOpEd's A/B issue stance):
  partition L / C / R = the AllSides *outlet-level* media-bias rating of the article's source,
  as shipped in the NeuS file (`stance`, with the finer `stance_specific`). It says nothing about
  what this particular article argues. Reports must call it "outlet lean", not "stance".

Gold, used only for evaluation and never indexed: the `roundup` (neutral summary) and the three
article ids of the story. Articles in this file are lead paragraphs (median ~90 words), so each
article becomes one passage.
"""
from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass, field
from pathlib import Path

from perspectivetrace.schemas import Document

SIDES = {"left": "L", "center": "C", "right": "R"}


@dataclass
class NeusGold:
    topic_id: str
    issue: str
    topic: str
    roundup: str
    doc_ids: dict[str, str]


@dataclass
class NeusReport:
    stories: int = 0
    stories_kept: int = 0
    documents_kept: int = 0
    excluded_empty_body: list[str] = field(default_factory=list)
    excluded_duplicate_text: dict[str, str] = field(default_factory=dict)
    stories_incomplete: list[str] = field(default_factory=list)


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_neus(path: str | Path) -> tuple[list[Document], list[NeusGold], NeusReport]:
    with open(path, encoding="utf-8") as f:
        stories = json.load(f)
    rep = NeusReport(stories=len(stories))
    docs: list[Document] = []
    gold: list[NeusGold] = []
    seen: dict[str, str] = {}
    for i, story in enumerate(stories):
        tid = f"NEUS-{i:04d}"
        issue = " ".join(str(story.get("issue") or "").split())
        kept: dict[str, str] = {}
        for side, part in SIDES.items():
            art = story.get(side) or {}
            doc_id = f"{tid}-{part}"
            text = "\n\n".join(p.strip() for p in (art.get("newBody") or []) if p and p.strip())
            if not text:
                rep.excluded_empty_body.append(doc_id)
                continue
            h = sha256(text)
            if h in seen:
                rep.excluded_duplicate_text[doc_id] = seen[h]
                continue
            seen[h] = doc_id
            kept[part] = doc_id
            docs.append(Document(
                doc_id=doc_id, dataset="neus_allsides", topic_id=tid,
                title=" ".join(str(art.get("newsTitle") or issue).split()), text=text,
                url=art.get("newsLink") or None, outlet=art.get("newsSource") or None, content_hash=h,
                ideology_label=part, outlet_bias_label=art.get("stance_specific") or art.get("stance"),
                label_provenance="AllSides outlet-level media bias rating, as shipped in the NeuS file",
            ))
        if len(kept) < 3:
            rep.stories_incomplete.append(tid)
        else:
            rep.stories_kept += 1
        gold.append(NeusGold(tid, issue, str(story.get("topic") or ""),
                             " ".join(story.get("roundup") or []).strip(), kept))
    rep.documents_kept = len(docs)
    return docs, gold, rep


def select_neus_queries(gold: list[NeusGold], n_test: int, n_dev: int, seed: int) -> list[dict]:
    """Pick complete stories (all three sides kept), at most one per AllSides topic per split,
    no dev story sharing a topic with a test story. Deterministic for a fixed seed."""
    complete = [g for g in gold if len(g.doc_ids) == 3 and g.issue]
    rng = random.Random(seed)
    order = complete[:]
    rng.shuffle(order)
    rows, used_topics = [], set()
    for split, n in (("test", n_test), ("dev", n_dev)):
        taken = 0
        for g in order:
            if taken == n:
                break
            key = g.topic.lower() or g.topic_id
            if key in used_topics:
                continue
            used_topics.add(key)
            rows.append({"query_id": g.topic_id, "topic_id": g.topic_id, "query": g.issue, "split": split,
                         "group": g.topic or "other", "gold_doc_ids": dict(sorted(g.doc_ids.items()))})
            taken += 1
        if taken < n:
            raise ValueError(f"only {taken} distinct-topic stories available for {split}, need {n}")
    return rows
