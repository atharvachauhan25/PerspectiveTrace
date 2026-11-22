"""Acceptance tests for corpus + retrieval (Completeness matrix rows 1, 4, 5, 6; 20 Oct plan §12.2).

Tests that need the real MultiOpEd CSV are skipped when data/raw/MultiOpEd.csv is absent
(run scripts/get_multioped.sh first). The rest run anywhere.
"""
from __future__ import annotations

import csv
import random
from pathlib import Path

import numpy as np
import pytest

from perspectivetrace.data.chunker import chunk_corpus, chunk_document
from perspectivetrace.data.multioped import load_multioped, sha256
from perspectivetrace.data.splits import official_split
from perspectivetrace.retrieval.bm25_index import BM25Index
from perspectivetrace.retrieval.dense_index import DenseIndex
from perspectivetrace.retrieval.hash_encoder import HashEncoder
from perspectivetrace.retrieval.partitioned import POOLED, Retriever, pack, rrf
from perspectivetrace.schemas import Document, RetrievalBundle, RetrievalHit

CSV = Path("data/raw/MultiOpEd.csv")
needs_data = pytest.mark.skipif(not CSV.exists(), reason="MultiOpEd.csv not downloaded (scripts/get_multioped.sh)")


def _doc(text: str, doc_id: str = "X-A", stance: str = "A") -> Document:
    return Document(doc_id=doc_id, dataset="t", topic_id="X", title="q", text=text, content_hash=sha256(text),
                    issue_stance=stance, label_provenance="test")


@pytest.fixture(scope="module")
def loaded():
    return load_multioped(str(CSV))


# ---------------------------------------------------------------- data (needs CSV)
@needs_data
def test_passages_are_exact_slices(loaded):
    docs, _, _ = loaded
    passages = chunk_corpus(docs[:300], 250, 50)
    by_doc = {d.doc_id: d for d in docs}
    for p in passages:
        d = by_doc[p.doc_id]
        assert d.text[p.char_start:p.char_end] == p.text
        assert p.partition_id == d.issue_stance and p.topic_id == d.topic_id


def _authors_test_pairs() -> list[int]:
    """Re-implementation of CogComp/MultiOpEd utils.load_csv's split (question titles only)."""
    with open(CSV, newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))[1:]
    query = [r[1].replace("\n", "") for r in rows]
    pairs = [(query[i], i // 2) for i in range(0, len(query) - 1, 2)]
    random.Random(4).shuffle(pairs)
    return [p[1] for p in pairs[len(pairs) * 8 // 10:]]


@needs_data
def test_split_matches_authors_code():
    split = official_split(1397, 4)
    assert [len(split[k]) for k in ("train", "dev", "test")] == [977, 140, 280]
    assert split["test"] == _authors_test_pairs()


# ---------------------------------------------------------------- chunker (no data needed)
def test_chunk_size_overlap_and_offsets():
    text = " ".join(f"Sentence number {i} has exactly seven words." for i in range(200))
    ps = chunk_document(_doc(text), "A", 70, 14)
    assert all(len(p.text.split()) <= 70 for p in ps)
    assert all(ps[i + 1].char_start < ps[i].char_end for i in range(len(ps) - 1))      # overlapping
    assert ps[0].char_start == 0 and ps[-1].char_end == len(text)
    assert all(text[p.char_start:p.char_end] == p.text for p in ps)


def test_chunker_keeps_unicode_and_quotes_exact():
    text = "“We won’t stop,” she said.  Café owners agreed!  Prices rose 3.5% in 2019? Yes."
    ps = chunk_document(_doc(text), "A", 6, 2)
    assert all(text[p.char_start:p.char_end] == p.text for p in ps)


# ---------------------------------------------------------------- retrieval (synthetic corpus)
TOPICS = {
    "A": ["carbon tax helps the climate and cuts emissions", "raise the minimum wage to support workers",
          "school vouchers give parents choice", "stricter gun laws save lives"],
    "B": ["carbon tax hurts farmers and raises fuel prices", "minimum wage hikes destroy small business jobs",
          "school vouchers drain public school funding", "gun laws punish law-abiding owners"],
}


def _retriever(k: int = 3, budget: int = 2400) -> Retriever:
    docs = [_doc((t + ". ") * 20, f"T{i}-{s}", s) for s, ts in TOPICS.items() for i, t in enumerate(ts)]
    ps = chunk_corpus(docs, 40, 10)
    enc = HashEncoder()
    vec = enc.encode_passages([p.text for p in ps])
    groups = {s: [i for i, p in enumerate(ps) if p.partition_id == s] for s in TOPICS}
    groups[POOLED] = list(range(len(ps)))
    bm25 = {key: BM25Index().build([ps[i] for i in ix]) for key, ix in groups.items()}
    dense = {key: DenseIndex().build([ps[i].passage_id for i in ix], vec[ix]) for key, ix in groups.items()}
    return Retriever(ps, enc, bm25, dense, k_per_partition=k, token_budget=budget)


@pytest.mark.parametrize("mode", ["bm25", "dense", "hybrid"])
def test_partition_isolation_k_and_budget(mode):
    ret = _retriever(k=3, budget=200)
    part = ret.retrieve_partitioned("carbon tax", mode)
    pooled = ret.retrieve_pooled("carbon tax", mode)
    assert isinstance(part, RetrievalBundle) and isinstance(pooled, RetrievalBundle)
    for stance, hits in part.hits_by_partition.items():
        assert hits and all(isinstance(h, RetrievalHit) and h.passage.partition_id == stance for h in hits)
        assert len(hits) <= 3
    assert part.actual_tokens <= 200 and pooled.actual_tokens <= 200          # same total budget
    assert len(pooled.hits_by_partition[POOLED]) <= 3 * 2
    assert part.k_per_partition == pooled.k_per_partition == 3


def test_partitioned_returns_both_sides_for_topic():
    ret = _retriever()
    b = ret.retrieve_partitioned("carbon tax", "bm25")
    assert b.hits_by_partition["A"][0].passage.doc_id == "T0-A"
    assert b.hits_by_partition["B"][0].passage.doc_id == "T0-B"


def test_bundle_round_trips_through_json():
    b = _retriever().retrieve_partitioned("school vouchers", "hybrid")
    assert RetrievalBundle.model_validate_json(b.model_dump_json()) == b


def test_pack_marks_truncation():
    ps = {"a": chunk_document(_doc("one two three four five."), "A", 250, 0)[0]}
    kept, used, trunc = pack([("a", 1.0)], ps, max_hits=3, budget=2, counter=lambda t: len(t.split()))
    assert kept == [] and used == 0 and trunc


def test_dense_requires_normalised_vectors():
    with pytest.raises(ValueError):
        DenseIndex().build(["a", "b"], np.ones((2, 4), dtype="float32"))


def test_rrf_order():
    out = dict(rrf([["a", "b"], ["b", "c"]], k=60))
    assert out["b"] > out["a"] > out["c"]
