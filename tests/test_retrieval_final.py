"""Tests for the final retrieval work (Aaditya, 27 Nov): frozen-question eval + T2 statistics,
default mode, NeuS 3-way adapter (E5), supplementary encoders (E4), relevance pool, RSS demo feed.

Everything here runs without the datasets or a GPU; the tests that read the real NeuS file are
skipped when data/raw/neus_allsides.json is absent.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import pytest
import yaml

from perspectivetrace import cli, corpus_cli
from perspectivetrace.data.chunker import chunk_corpus
from perspectivetrace.data.neus import load_neus, select_neus_queries
from perspectivetrace.retrieval.bm25_index import BM25Index
from perspectivetrace.retrieval.dense_index import DenseIndex
from perspectivetrace.retrieval.evaluation import (bootstrap_ci, evaluate_queries, ndcg, paired_permutation_p,
                                                   summarise)
from perspectivetrace.retrieval.hash_encoder import HashEncoder
from perspectivetrace.retrieval.partitioned import POOLED, Retriever

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import rss_demo_feed  # noqa: E402

NEUS = Path("data/raw/neus_allsides.json")
needs_neus = pytest.mark.skipif(not NEUS.exists(), reason="NeuS file not downloaded (scripts/get_neus.ps1)")


# ---------------------------------------------------------------- synthetic NeuS file
def _story(issue: str, topic: str, bodies: dict[str, list[str]], roundup: str = "Neutral roundup text.") -> dict:
    s = {"issue": issue, "topic": topic, "roundup": [roundup]}
    for side, body in bodies.items():
        s[side] = {"stance": side, "stance_specific": f"lean {side}", "newsSource": f"{side} outlet",
                   "newsTitle": f"{issue} ({side})", "newsLink": f"https://{side}.example.com/a",
                   "newBody": body, "topicID": "1", "opinionTag": None}
    return s


@pytest.fixture()
def neus_file(tmp_path: Path) -> Path:
    stories = []
    for i, topic in enumerate(["Taxes", "Taxes", "Guns", "Climate", "Health", "Courts", "Trade", "Media"]):
        stories.append(_story(f"Issue {i} about {topic.lower()}", topic,
                              {s: [f"{s} paragraph one on {topic} story {i}.", f"{s} paragraph two."]
                               for s in ("left", "center", "right")}))
    stories.append(_story("Broken story", "Other", {"left": [], "center": ["c text"], "right": ["r text"]}))
    stories.append(_story("Copy story", "Copies", {"left": ["left paragraph one on Taxes story 0.", "left paragraph two."],
                                                   "center": ["unique c"], "right": ["unique r"]}))
    p = tmp_path / "neus.json"
    p.write_text(json.dumps(stories), encoding="utf-8")
    return p


def test_neus_labels_gold_and_exclusions(neus_file):
    docs, gold, rep = load_neus(neus_file)
    assert {d.ideology_label for d in docs} == {"L", "C", "R"}
    assert all(d.issue_stance is None and d.dataset == "neus_allsides" for d in docs)
    assert all("outlet-level" in d.label_provenance for d in docs)
    assert rep.excluded_empty_body == ["NEUS-0008-L"]
    assert rep.excluded_duplicate_text == {"NEUS-0009-L": "NEUS-0000-L"}
    assert rep.stories_incomplete == ["NEUS-0008", "NEUS-0009"]
    assert all("Neutral roundup" not in d.text for d in docs)             # gold summary is never indexed
    assert gold[0].doc_ids == {"L": "NEUS-0000-L", "C": "NEUS-0000-C", "R": "NEUS-0000-R"}
    for d in docs:                                                        # passages stay exact slices
        for p in chunk_corpus([d], 250, 50):
            assert d.text[p.char_start:p.char_end] == p.text and p.partition_id == d.ideology_label


def test_neus_query_selection(neus_file):
    _, gold, _ = load_neus(neus_file)
    rows = select_neus_queries(gold, 4, 2, seed=7)
    assert rows == select_neus_queries(gold, 4, 2, seed=7)               # deterministic
    topics = [r["group"] for r in rows]
    assert len(topics) == len(set(topics))                               # one story per topic, dev/test disjoint
    assert all(set(r["gold_doc_ids"]) == {"C", "L", "R"} for r in rows)  # only complete stories
    with pytest.raises(ValueError):
        select_neus_queries(gold, 10, 5, seed=7)


@needs_neus
def test_real_neus_file():
    assert hashlib.sha1(NEUS.read_bytes()).hexdigest() == "8f31da936ce5434100c504c34959eb5ebfc3afcd"
    docs, gold, rep = load_neus(NEUS)
    assert (rep.stories, rep.stories_kept, len(docs)) == (3066, 3058, 9189)
    cfg = yaml.safe_load(open("config.yaml", encoding="utf-8"))
    rows = select_neus_queries(gold, 30, 10, cfg["splits"]["selection_seed"])
    committed = json.loads(Path("artifacts/manifests/queries_neus.json").read_text(encoding="utf-8"))
    assert [r["query_id"] for r in rows if r["split"] == "test"] == [q["query_id"] for q in committed["held_out_queries"]]


def test_committed_neus_manifest():
    m = json.loads(Path("artifacts/manifests/queries_neus.json").read_text(encoding="utf-8"))
    test, dev = m["held_out_queries"], m["dev_queries"]
    assert (len(test), len(dev)) == (30, 10)
    assert len({q["group"] for q in test + dev}) == 40
    assert all(set(q["gold_doc_ids"]) == {"C", "L", "R"} and q["query"].strip() for q in test + dev)
    assert "outlet lean" in m["description"]


# ---------------------------------------------------------------- statistics
def test_ndcg_bootstrap_and_permutation():
    assert ndcg([1, 0, 0], 3) == 1.0 and ndcg([0, 0, 0], 3) == 0.0
    lo, hi = bootstrap_ci([0.0, 1.0] * 20)
    assert lo < 0.5 < hi and 0 <= lo and hi <= 1
    assert bootstrap_ci([0.7] * 10) == [0.7, 0.7]
    assert paired_permutation_p([1.0] * 5, [1.0] * 5) == 1.0
    assert paired_permutation_p([1.0] * 30, [0.4] * 30) < 0.01
    assert paired_permutation_p([1, 0, 1, 0], [0, 1, 0, 1]) > 0.5


TOPICS = {"L": ["carbon tax saves the planet", "raise wages for workers", "expand public healthcare"],
          "C": ["carbon tax debate continues in congress", "wage bill faces vote", "healthcare costs studied"],
          "R": ["carbon tax kills jobs", "wage hikes hurt small business", "public healthcare is too costly"]}


def _three_way() -> Retriever:
    from perspectivetrace.schemas import Document
    docs = [Document(doc_id=f"T{i}-{s}", dataset="t", topic_id=f"T{i}", title=t, text=(t + ". ") * 15,
                     content_hash=f"{s}{i}", ideology_label=s, label_provenance="test")
            for s, ts in TOPICS.items() for i, t in enumerate(ts)]
    ps = chunk_corpus(docs, 40, 10)
    enc = HashEncoder()
    vec = enc.encode_passages([p.text for p in ps])
    groups = {s: [i for i, p in enumerate(ps) if p.partition_id == s] for s in TOPICS}
    groups[POOLED] = list(range(len(ps)))
    bm25 = {k: BM25Index().build([ps[i] for i in ix]) for k, ix in groups.items()}
    dense = {k: DenseIndex().build([ps[i].passage_id for i in ix], vec[ix]) for k, ix in groups.items()}
    return Retriever(ps, enc, bm25, dense, k_per_partition=2, token_budget=600)


@pytest.mark.parametrize("mode", ["bm25", "dense", "hybrid"])
def test_evaluate_three_partitions(mode):
    ret = _three_way()
    qs = [{"query_id": "T0", "query": "carbon tax", "group": "env"},
          {"query_id": "T1", "query": "wages", "group": "econ",
           "gold_doc_ids": {"L": "T1-L", "C": "T1-C", "R": "T1-R"}}]
    rows = evaluate_queries(ret, qs, mode, 3)
    assert [r["query_id"] for r in rows] == ["T0", "T1"]
    assert all(r["balance_partitioned"] == 1.0 for r in rows)          # 2 hits from each of L, C, R
    assert all(0 <= r["balance_pooled"] <= 1 and r["tokens_pooled"] <= 600 for r in rows)
    s = summarise(rows, 3)
    assert s["n_queries"] == 2 and set(s["by_group"]) == {"env", "econ"}
    assert "recall@3_per_partition_ci95" in s and "balance_partitioned_vs_pooled_p" in s
    if mode == "bm25":
        assert rows[0]["recall"] == 1.0                                # own article found in every partition


# ---------------------------------------------------------------- CLI: default mode, datasets, queries, encoders
def test_default_mode_is_dense_and_overridable():
    cfg = yaml.safe_load(open("config.yaml", encoding="utf-8"))
    assert corpus_cli.default_mode(cfg) == "dense"
    assert corpus_cli.resolve_mode(cfg, None) == "dense" and corpus_cli.resolve_mode(cfg, "bm25") == "bm25"
    with pytest.raises(SystemExit):
        corpus_cli.default_mode({"retrieval": {"default_mode": "magic"}})
    assert corpus_cli.default_mode({"retrieval": {}}) == "hybrid"     # old configs keep the old behaviour
    p = cli.build_parser()
    assert p.parse_args(["run", "q"]).mode is None and p.parse_args(["run", "q"]).dataset == "multioped"
    a = p.parse_args(["eval-retrieval", "--dataset", "neus", "--split", "test", "--encoder", "e5"])
    assert (a.dataset, a.mode, a.encoder) == ("neus", None, "e5")


def test_dataset_paths_are_separate():
    cfg = yaml.safe_load(open("config.yaml", encoding="utf-8"))
    m, n = corpus_cli._paths(cfg), corpus_cli._paths(cfg, "neus")
    assert n["processed"] == m["processed"] / "neus" and n["index"] == m["index"] / "neus"
    with pytest.raises(SystemExit):
        corpus_cli._paths(cfg, "polisum")


def test_load_queries_json_and_csv(tmp_path):
    q = corpus_cli.load_queries("artifacts/manifests/queries.json", "test")
    assert len(q) == 30 and all(x["gold_doc_ids"] == {"A": f"{x['query_id']}-A", "B": f"{x['query_id']}-B"} for x in q)
    assert len(corpus_cli.load_queries("artifacts/manifests/queries.json", "dev")) == 10
    f = tmp_path / "q.csv"
    f.write_text("query_id,split,query\nMOE-1,dev,a?\nMOE-2,test,b?\n", encoding="utf-8")
    assert [r["query_id"] for r in corpus_cli.load_queries(f, "test")] == ["MOE-2"]


def test_encoder_registry():
    cfg = yaml.safe_load(open("config.yaml", encoding="utf-8"))
    assert {"bge", "hash", "e5", "qwen3"} <= set(corpus_cli.encoder_names(cfg))
    assert isinstance(corpus_cli.get_encoder(cfg, "hash"), HashEncoder)
    with pytest.raises(SystemExit):
        corpus_cli.get_encoder(cfg, "word2vec")
    assert cfg["retrieval"]["extra_encoders"]["e5"]["query_prefix"] == "query: "


def test_eval_end_to_end_on_three_way_corpus(tmp_path):
    """ingest-like files -> embed (hash) -> build-indexes -> eval-retrieval, all under tmp_path."""
    cfg = yaml.safe_load(open("config.yaml", encoding="utf-8"))
    cfg["corpus"].update(processed_dir=str(tmp_path / "proc"), manifests_dir=str(tmp_path / "man"))
    cfg["retrieval"]["index_dir"] = str(tmp_path / "idx")
    cfg["paths"]["artifacts_dir"] = str(tmp_path / "art")
    ret = _three_way()
    proc = tmp_path / "proc" / "neus"
    proc.mkdir(parents=True)
    (proc / "passages.jsonl").write_text("".join(p.model_dump_json() + "\n" for p in ret.passages.values()), encoding="utf-8")
    manifest = {"held_out_queries": [{"query_id": f"T{i}", "query": TOPICS["L"][i], "split": "test", "group": "g",
                                      "gold_doc_ids": {s: f"T{i}-{s}" for s in TOPICS}} for i in range(3)],
                "dev_queries": []}
    qf = tmp_path / "man" / "queries_neus.json"
    qf.parent.mkdir(parents=True)
    qf.write_text(json.dumps(manifest), encoding="utf-8")
    ns = argparse.Namespace(dataset="neus", encoder="hash")
    assert corpus_cli.cmd_embed(cfg, ns) == 0 and corpus_cli.cmd_build(cfg, ns) == 0
    ev = argparse.Namespace(dataset="neus", encoder="hash", mode=None, split="test", k=3, queries=None)
    assert corpus_cli.cmd_eval(cfg, ev) == 0
    out = json.loads((tmp_path / "art" / "tables" / "retrieval_neus_test_dense_hash_k3.json").read_text())
    assert out["partitions"] == ["C", "L", "R"] and out["n_queries"] == 3 and len(out["per_query"]) == 3
    assert out["mode"] == "dense"                                       # came from retrieval.default_mode


# ---------------------------------------------------------------- relevance pool scoring
def test_relevance_kappa():
    sys.path.insert(0, "scripts")
    import score_relevance_pool as s
    assert s.kappa([0, 1, 1, 0], [0, 1, 1, 0], [0, 1]) == 1.0
    assert s.kappa([0, 1, 2, 2], [0, 1, 2, 2], [0, 1, 2], weighted=True) == 1.0
    assert s.kappa([0, 0, 1, 1], [1, 1, 0, 0], [0, 1]) < 0
    assert s.ndcg_bundle([2, 2], [2, 2, 0]) == 1.0 and s.ndcg_bundle([0, 2], [2, 0]) < 1.0


# ---------------------------------------------------------------- RSS demo feed
RSS = b"""<?xml version="1.0"?><rss version="2.0"><channel><title>x</title>
<item><title>Senate passes &amp; debates <b>bill</b></title><link>https://edition.cnn.com/a</link>
<description>&lt;p&gt;Summary here.&lt;/p&gt;</description><pubDate>Thu, 26 Nov 2026 10:00:00 GMT</pubDate></item>
</channel></rss>"""
ATOM = b"""<?xml version="1.0"?><feed xmlns="http://www.w3.org/2005/Atom"><title>y</title>
<entry><title>House vote</title><link href="https://www.foxnews.com/b"/><summary>Short.</summary>
<updated>2026-11-26T10:00:00Z</updated></entry></feed>"""


def test_rss_and_atom_parsing():
    r = rss_demo_feed.parse_feed(RSS)
    assert r == [{"title": "Senate passes & debates bill", "link": "https://edition.cnn.com/a",
                  "summary": "Summary here.", "date": "Thu, 26 Nov 2026 10:00:00 GMT"}]
    a = rss_demo_feed.parse_feed(ATOM)
    assert a[0]["link"] == "https://www.foxnews.com/b" and a[0]["title"] == "House vote"


def test_domain_map_and_lookup(tmp_path):
    rows = [{"url": "https://www.cnn.com/x", "ideology_label": "L"}] * 12 + \
           [{"url": "https://mixed.com/x", "ideology_label": lab} for lab in "LLLLLLRRRRRR"] + \
           [{"url": "https://tiny.com/x", "ideology_label": "C"}] * 3
    f = tmp_path / "documents.jsonl"
    f.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    m = rss_demo_feed.build_domain_map(f)
    assert set(m) == {"cnn.com"}                                        # mixed and tiny outlets are dropped
    assert rss_demo_feed.lookup(m, "edition.cnn.com")["label"] == "L"
    assert rss_demo_feed.lookup(m, "notcnn.com") is None


def test_committed_outlet_map_covers_default_feeds():
    m = json.loads(Path("artifacts/manifests/outlet_lean_from_neus.json").read_text(encoding="utf-8"))["domains"]
    cfg = yaml.safe_load(open("config.yaml", encoding="utf-8"))
    leans = {rss_demo_feed.lookup(m, rss_demo_feed.domain(u))["label"] for u in cfg["demo"]["rss_feeds"]}
    assert leans == {"L", "C", "R"}


def test_build_pool_systems_hidden_from_sheets():
    import build_relevance_pool as b
    ret = _three_way()
    systems = b.systems_for(ret, "carbon tax", ["bm25", "dense"])
    assert set(systems) == {"partitioned_bm25", "pooled_bm25", "partitioned_dense", "pooled_dense"}
    assert all(len(ids) <= 6 for ids in systems.values())
    assert not {"system", "rank", "score", "partition", "partition_id"} & set(b.HEADER)
    assert "relevance" in b.HEADER


def test_l2_normalise_fixes_half_precision_norms():
    import numpy as np
    from perspectivetrace.retrieval.dense_index import l2_normalise
    rng = np.random.default_rng(0)
    v = rng.normal(size=(50, 16)).astype("float32")
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    half = v.astype(np.float16).astype("float32") * 1.004             # like bfloat16 output: norms off by ~0.4%
    with pytest.raises(ValueError):
        DenseIndex().build([str(i) for i in range(50)], half)
    DenseIndex().build([str(i) for i in range(50)], l2_normalise(half))
    bad = v.copy()
    bad[3, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        l2_normalise(bad)
