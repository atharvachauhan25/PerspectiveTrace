"""Corpus + retrieval CLI commands (Aaditya), registered into perspectivetrace.cli.

  python -m perspectivetrace.cli ingest                      # load, chunk, ledger, stats, draft queries
  python -m perspectivetrace.cli embed [--encoder bge|hash]  # passage embeddings (GPU job)
  python -m perspectivetrace.cli build-indexes [--encoder]   # BM25 + FAISS per partition and pooled
  python -m perspectivetrace.cli retrieve "question?" [--mode hybrid|bm25|dense]
  python -m perspectivetrace.cli eval-retrieval --split dev  # Recall@k, nDCG@k, stance balance

`--encoder hash` is a dependency-free stand-in for tests and smoke runs; never report its numbers.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import statistics
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from perspectivetrace.config import load_config
from perspectivetrace.data.chunker import chunk_corpus, n_words
from perspectivetrace.data.multioped import load_multioped
from perspectivetrace.data.splits import draft_topic_group, official_split, select_queries, write_query_csv
from perspectivetrace.retrieval.bm25_index import BM25Index
from perspectivetrace.retrieval.dense_index import DenseIndex
from perspectivetrace.retrieval.partitioned import POOLED, Retriever
from perspectivetrace.schemas import Document, Passage


def _sha1_file(path: str) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha1(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def _paths(cfg: dict[str, Any]) -> dict[str, Path]:
    c = cfg["corpus"]
    return {"processed": Path(c["processed_dir"]), "manifests": Path(c["manifests_dir"]),
            "index": Path(cfg["retrieval"]["index_dir"])}


def read_passages(cfg: dict[str, Any]) -> list[Passage]:
    with open(_paths(cfg)["processed"] / "passages.jsonl", encoding="utf-8") as f:
        return [Passage.model_validate_json(line) for line in f]


def get_encoder(cfg: dict[str, Any], name: str):
    if name == "hash":
        from perspectivetrace.retrieval.hash_encoder import HashEncoder
        return HashEncoder()
    from perspectivetrace.retrieval.dense_index import BGEEncoder
    r = cfg["retrieval"]
    revision = cfg.get("pilot_measured", {}).get("models", {}).get("bge_large", {}).get("revision")
    return BGEEncoder(r["dense_model"], r["dense_query_instruction"], r.get("embed_batch_size", 32), revision=revision)


# ------------------------------------------------------------------ ingest
def cmd_ingest(cfg: dict[str, Any], _args: argparse.Namespace) -> int:
    c, r, s = cfg["corpus"], cfg["retrieval"], cfg["splits"]
    p = _paths(cfg)
    src_sha1 = _sha1_file(c["multioped_csv"])
    if c.get("multioped_sha1") and src_sha1 != c["multioped_sha1"]:
        raise SystemExit(f"MultiOpEd.csv SHA-1 {src_sha1} != expected {c['multioped_sha1']}; the dataset changed.")
    docs, gold, rep = load_multioped(c["multioped_csv"], c.get("fallback_to_paragraph", False))
    passages = chunk_corpus(docs, r["passage_tokens"], r["passage_overlap"])

    by_doc = {d.doc_id: d for d in docs}
    bad = [q.passage_id for q in passages if by_doc[q.doc_id].text[q.char_start:q.char_end] != q.text]
    if bad:
        raise SystemExit(f"{len(bad)} passages are not exact slices of their documents, e.g. {bad[:3]}")

    p["processed"].mkdir(parents=True, exist_ok=True)
    p["manifests"].mkdir(parents=True, exist_ok=True)
    with open(p["processed"] / "documents.jsonl", "w", encoding="utf-8") as f:
        f.writelines(d.model_dump_json() + "\n" for d in docs)
    with open(p["processed"] / "passages.jsonl", "w", encoding="utf-8") as f:
        f.writelines(q.model_dump_json() + "\n" for q in passages)
    with open(p["processed"] / "gold_multioped.jsonl", "w", encoding="utf-8") as f:  # evaluation only, never indexed
        f.writelines(json.dumps(asdict(g), ensure_ascii=False) + "\n" for g in gold)

    partitions = {}
    for part in sorted({q.partition_id for q in passages}):
        ids = sorted(q.passage_id for q in passages if q.partition_id == part)
        partitions[part] = {"n_passages": len(ids), "n_docs": len({q.doc_id for q in passages if q.partition_id == part}),
                            "passage_ids_sha1": _sha1("\n".join(ids))}
    all_ids_sha1 = _sha1("\n".join(sorted(q.passage_id for q in passages)))
    corpus_version = f"multioped-{src_sha1[:8]}-w{r['passage_tokens']}o{r['passage_overlap']}-{all_ids_sha1[:8]}"

    ledger = {
        "dataset": "multioped", "source_file": c["multioped_csv"], "source_sha1": src_sha1,
        "rows": rep.rows, "pairs": rep.pairs, "documents_kept": rep.documents_kept,
        "excluded_missing_text": {"count": len(rep.excluded_missing_text), "reason": "articles field is the literal 'N/A'",
                                  "doc_ids": rep.excluded_missing_text},
        "excluded_duplicate_text": {"count": len(rep.excluded_duplicate_text), "dropped_to_kept": rep.excluded_duplicate_text},
        "support_typos_fixed": rep.support_typos_fixed, "bad_pairs": rep.bad_pairs,
        "label_scheme": "issue_stance: A = argues yes to its own question, B = argues no. NOT left/right ideology.",
        "gold_fields_not_indexed": ["original_text", "replaced_text", "paragraph"],
        "partitions": partitions, "corpus_version": corpus_version,
        "access": {"multioped": "public GitHub (no license file: do not redistribute the CSV)",
                   "polisum": "requested; adapter pending data", "neus_allsides": "public GitHub, separate protocol"},
    }
    (p["manifests"] / "ledger_multioped.json").write_text(json.dumps(ledger, indent=2), encoding="utf-8")

    words = [n_words(d.text) for d in docs]
    stats = {
        "documents": len(docs), "passages": len(passages),
        "docs_per_partition": dict(sorted(Counter(d.issue_stance for d in docs).items())),
        "passages_per_partition": dict(sorted(Counter(q.partition_id for q in passages).items())),
        "doc_words_mean": round(statistics.mean(words), 1), "doc_words_median": statistics.median(words),
        "passage_words_mean": round(statistics.mean(n_words(q.text) for q in passages), 1),
        "passages_per_doc_mean": round(len(passages) / len(docs), 2),
    }
    (p["manifests"] / "stats_multioped.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")

    split = official_split(rep.pairs, s["seed"])
    questions = {d.topic_id: d.title for d in docs}
    usable = {t for t, n in Counter(d.topic_id for d in docs).items() if n == 2}
    rows = select_queries(questions, usable, split, s["n_test_queries"], s["n_dev_queries"],
                          s["per_group_test"], s["selection_seed"])
    write_query_csv(rows, str(p["processed"] / "queries_draft.csv"))
    with open(p["processed"] / "queries_candidates.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["query_id", "split", "usable", "draft_group", "query"])
        for part in ("dev", "test"):
            for i in split[part]:
                tid = f"MOE-{i:04d}"
                if tid in questions:
                    w.writerow([tid, part, tid in usable, draft_topic_group(questions[tid]), questions[tid]])
    (p["manifests"] / "official_split_multioped.json").write_text(
        json.dumps({k: [f"MOE-{i:04d}" for i in v] for k, v in split.items()}), encoding="utf-8")

    print(json.dumps({**stats, "excluded_missing_text": len(rep.excluded_missing_text),
                      "excluded_duplicates": len(rep.excluded_duplicate_text),
                      "split_sizes": {k: len(v) for k, v in split.items()},
                      "corpus_version": corpus_version}, indent=2))
    print(f"\nNext: set project.corpus_version: {corpus_version} in config.yaml once the corpus is frozen.")
    return 0


# ------------------------------------------------------------------ embed / build
def cmd_embed(cfg: dict[str, Any], args: argparse.Namespace) -> int:
    import time
    passages = read_passages(cfg)
    enc = get_encoder(cfg, args.encoder)
    t0 = time.perf_counter()
    vecs = enc.encode_passages([q.text for q in passages])
    secs = time.perf_counter() - t0
    d = _paths(cfg)["index"]
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / f"passage_vectors_{args.encoder}.npy", vecs)
    (d / f"passage_vectors_{args.encoder}.ids.json").write_text(json.dumps([q.passage_id for q in passages]))
    log = {"encoder": args.encoder, "model": getattr(enc, "model_name", "hash"), "revision": getattr(enc, "revision", None),
           "n_passages": len(passages), "dim": int(vecs.shape[1]), "seconds": round(secs, 1)}
    try:
        import torch
        if torch.cuda.is_available():
            log.update(gpu=torch.cuda.get_device_name(0), peak_vram_mb=round(torch.cuda.max_memory_allocated() / 2**20, 1))
    except ImportError:
        pass
    m = _paths(cfg)["manifests"]
    m.mkdir(parents=True, exist_ok=True)
    (m / f"embed_{args.encoder}.json").write_text(json.dumps(log, indent=2))
    print(json.dumps(log, indent=2))
    return 0


def cmd_build(cfg: dict[str, Any], args: argparse.Namespace) -> int:
    passages = read_passages(cfg)
    r, d = cfg["retrieval"], _paths(cfg)["index"]
    groups = {part: [q for q in passages if q.partition_id == part] for part in sorted({q.partition_id for q in passages})}
    groups[POOLED] = passages
    vec_path = d / f"passage_vectors_{args.encoder}.npy"
    vecs = np.load(vec_path) if vec_path.exists() else None
    if vecs is not None:
        row = {pid: i for i, pid in enumerate(json.loads((d / f"passage_vectors_{args.encoder}.ids.json").read_text()))}
    for key, ps in groups.items():
        BM25Index(r["bm25_k1"], r["bm25_b"]).build(ps).save(str(d / "bm25" / key))
        if vecs is not None:
            DenseIndex().build([q.passage_id for q in ps], vecs[[row[q.passage_id] for q in ps]]).save(
                str(d / f"dense_{args.encoder}" / key))
        print(f"built {key}: {len(ps)} passages" + ("" if vecs is not None else "  (BM25 only: run embed first for dense)"))
    return 0


def load_retriever(cfg: dict[str, Any], encoder_name: str, need_dense: bool) -> Retriever:
    r, d = cfg["retrieval"], _paths(cfg)["index"]
    keys = sorted(os.listdir(d / "bm25"))
    bm25 = {k: BM25Index.load(str(d / "bm25" / k)) for k in keys}
    dense, enc = {}, None
    if need_dense:
        dense = {k: DenseIndex.load(str(d / f"dense_{encoder_name}" / k)) for k in keys}
        enc = get_encoder(cfg, encoder_name)
    proj = cfg.get("project", {})
    return Retriever(read_passages(cfg), enc, bm25, dense, k_per_partition=r["k_per_partition"],
                     token_budget=r["evidence_token_budget"], rrf_k=r["hybrid_rrf_k"],
                     n_candidates=r["candidates_per_retriever"], corpus_version=str(proj.get("corpus_version")),
                     index_version=str(proj.get("index_version")))


# ------------------------------------------------------------------ retrieve / eval
def cmd_retrieve(cfg: dict[str, Any], args: argparse.Namespace) -> int:
    ret = load_retriever(cfg, args.encoder, args.mode != "bm25")
    for name, bundle in (("partitioned", ret.retrieve_partitioned(args.query, args.mode)),
                         ("pooled", ret.retrieve_pooled(args.query, args.mode))):
        print(f"\n=== {name}: k={bundle.k_per_partition} budget={bundle.token_budget} "
              f"used={bundle.actual_tokens} truncated={bundle.truncated}")
        for part, hits in bundle.hits_by_partition.items():
            for h in hits:
                print(f"[{part}] #{h.rank} {h.passage.passage_id} partition={h.passage.partition_id} "
                      f"score={h.score:.4f} :: {h.passage.text[:100]!r}")
    return 0


def _ndcg(rels: list[int], k: int) -> float:
    dcg = sum(rel / math.log2(i + 2) for i, rel in enumerate(rels[:k]))
    ideal = sum(1 / math.log2(i + 2) for i in range(min(k, max(sum(rels), 1))))
    return dcg / ideal


def cmd_eval(cfg: dict[str, Any], args: argparse.Namespace) -> int:
    """Gold = the question's own editorial in each partition (document-level relevance)."""
    ret = load_retriever(cfg, args.encoder, args.mode != "bm25")
    p = _paths(cfg)
    qfile = Path(args.queries) if args.queries else p["processed"] / "queries_draft.csv"
    with open(qfile, encoding="utf-8") as f:
        qs = [row for row in csv.DictReader(f) if row["split"] == args.split]
    k = args.k
    rec, ndcg, bal_part, bal_pool, own_pool = [], [], [], [], []
    for q in qs:
        tid = q["query_id"]
        for part in ret.partitions:
            ranked = [ret.passages[pid].doc_id for pid, _ in ret.rank(q["query"], part, args.mode)][:k]
            rels = [int(doc == f"{tid}-{part}") for doc in ranked]
            rec.append(int(any(rels)))
            ndcg.append(_ndcg(rels, k))
        for bundle, sink in ((ret.retrieve_partitioned(q["query"], args.mode), bal_part),
                             (ret.retrieve_pooled(q["query"], args.mode), bal_pool)):
            cnt = Counter(h.passage.partition_id for hs in bundle.hits_by_partition.values() for h in hs)
            vals = [cnt.get(part, 0) for part in ret.partitions]
            sink.append(min(vals) / max(vals) if max(vals) else 0.0)
            if POOLED in bundle.hits_by_partition:
                docs = {h.passage.doc_id for h in bundle.hits_by_partition[POOLED]}
                own_pool.append(sum(f"{tid}-{part}" in docs for part in ret.partitions) / len(ret.partitions))
    res = {"split": args.split, "mode": args.mode, "encoder": args.encoder, "n_queries": len(qs), "k": k,
           "k_per_partition": ret.k, "token_budget": ret.budget,
           f"recall@{k}_per_partition": round(statistics.mean(rec), 3),
           f"ndcg@{k}_per_partition": round(statistics.mean(ndcg), 3),
           "stance_balance_partitioned": round(statistics.mean(bal_part), 3),
           "stance_balance_pooled": round(statistics.mean(bal_pool), 3),
           "pooled_own_editorial_coverage": round(statistics.mean(own_pool), 3)}
    out = Path(cfg["paths"]["artifacts_dir"]) / "tables"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"retrieval_{args.split}_{args.mode}_{args.encoder}_k{k}.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
    return 0


COMMANDS = {"ingest": cmd_ingest, "embed": cmd_embed, "build-indexes": cmd_build,
            "retrieve": cmd_retrieve, "eval-retrieval": cmd_eval}


def register(sub: argparse._SubParsersAction) -> None:
    """Add corpus/retrieval subcommands to the main CLI parser."""
    for name, help_ in (("ingest", "Load MultiOpEd, chunk, write ledger/stats/draft queries"),
                        ("embed", "Compute passage embeddings"), ("build-indexes", "Build BM25 + FAISS indexes")):
        sp = sub.add_parser(name, help=help_)
        sp.add_argument("--config", default="config.yaml")
        if name != "ingest":
            sp.add_argument("--encoder", default="bge", choices=["bge", "hash"])
    sp = sub.add_parser("retrieve", help="Show partitioned vs pooled hits for a question")
    sp.add_argument("query")
    sp.add_argument("--config", default="config.yaml")
    sp.add_argument("--mode", default="hybrid", choices=["hybrid", "bm25", "dense"])
    sp.add_argument("--encoder", default="bge", choices=["bge", "hash"])
    sp = sub.add_parser("eval-retrieval", help="Recall@k, nDCG@k and stance balance on dev/test queries")
    sp.add_argument("--config", default="config.yaml")
    sp.add_argument("--split", default="dev", choices=["dev", "test"])
    sp.add_argument("--mode", default="hybrid", choices=["hybrid", "bm25", "dense"])
    sp.add_argument("--encoder", default="bge", choices=["bge", "hash"])
    sp.add_argument("--k", type=int, default=8)
    sp.add_argument("--queries", default=None, help="CSV with query_id,split,query (default: queries_draft.csv)")


def dispatch(args: argparse.Namespace) -> int | None:
    """Run a corpus/retrieval command, or return None if the command is not ours."""
    fn = COMMANDS.get(args.command)
    return None if fn is None else fn(load_config(args.config), args)
