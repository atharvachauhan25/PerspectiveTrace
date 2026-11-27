"""Corpus + retrieval CLI commands (Aaditya), registered into perspectivetrace.cli.

  python -m perspectivetrace.cli ingest                      # load, chunk, ledger, stats, draft queries
  python -m perspectivetrace.cli embed [--encoder bge|hash]  # passage embeddings (GPU job)
  python -m perspectivetrace.cli build-indexes [--encoder]   # BM25 + FAISS per partition and pooled
  python -m perspectivetrace.cli retrieve "question?" [--mode hybrid|bm25|dense]
  python -m perspectivetrace.cli eval-retrieval --split dev  # Recall@k, nDCG@k, stance balance
  python -m perspectivetrace.cli eval-retrieval --split test --queries artifacts/manifests/queries.json
  python -m perspectivetrace.cli ingest-neus                 # NeuS/AllSides 3-way (L/C/R) corpus, E5
  python -m perspectivetrace.cli <embed|build-indexes|retrieve|eval-retrieval> --dataset neus ...

`--encoder hash` is a dependency-free stand-in for tests and smoke runs; never report its numbers.
`--mode` defaults to config retrieval.default_mode (dense, chosen on dev on 22 Nov).
MultiOpEd (A/B issue stance) and NeuS (L/C/R outlet lean) live in separate folders and indexes
and are never merged.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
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
from perspectivetrace.retrieval.evaluation import evaluate_queries, summarise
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


DATASETS = ("multioped", "neus", "rss_demo")  # rss_demo: live headlines, demo only, never evaluated
MODES = ("hybrid", "bm25", "dense")


def _paths(cfg: dict[str, Any], dataset: str = "multioped") -> dict[str, Path]:
    """MultiOpEd keeps the original locations; other datasets get their own sub-folder."""
    if dataset not in DATASETS:
        raise SystemExit(f"unknown dataset {dataset!r}; choose from {DATASETS}")
    c = cfg["corpus"]
    proc, idx = Path(c["processed_dir"]), Path(cfg["retrieval"]["index_dir"])
    if dataset != "multioped":
        proc, idx = proc / dataset, idx / dataset
    return {"processed": proc, "manifests": Path(c["manifests_dir"]), "index": idx}


def default_mode(cfg: dict[str, Any]) -> str:
    mode = cfg.get("retrieval", {}).get("default_mode", "hybrid")
    if mode not in MODES:
        raise SystemExit(f"retrieval.default_mode must be one of {MODES}, got {mode!r}")
    return mode


def resolve_mode(cfg: dict[str, Any], mode: str | None) -> str:
    return default_mode(cfg) if mode is None else mode


def read_passages(cfg: dict[str, Any], dataset: str = "multioped") -> list[Passage]:
    with open(_paths(cfg, dataset)["processed"] / "passages.jsonl", encoding="utf-8") as f:
        return [Passage.model_validate_json(line) for line in f]


def encoder_names(cfg: dict[str, Any]) -> list[str]:
    return ["bge", "hash", *sorted(cfg.get("retrieval", {}).get("extra_encoders") or {})]


def get_encoder(cfg: dict[str, Any], name: str):
    r = cfg["retrieval"]
    if name == "hash":
        from perspectivetrace.retrieval.hash_encoder import HashEncoder
        return HashEncoder()
    if name == "bge":
        from perspectivetrace.retrieval.dense_index import BGEEncoder
        revision = cfg.get("pilot_measured", {}).get("models", {}).get("bge_large", {}).get("revision")
        return BGEEncoder(r["dense_model"], r["dense_query_instruction"], r.get("embed_batch_size", 32), revision=revision)
    extra = (r.get("extra_encoders") or {}).get(name)
    if extra is None:
        raise SystemExit(f"unknown encoder {name!r}; choose from {encoder_names(cfg)} (add others under retrieval.extra_encoders)")
    from perspectivetrace.retrieval.dense_index import SentenceTransformerEncoder
    return SentenceTransformerEncoder(
        extra["model"], query_prefix=extra.get("query_prefix", ""), passage_prefix=extra.get("passage_prefix", ""),
        query_prompt_name=extra.get("query_prompt_name"), batch_size=extra.get("batch_size", r.get("embed_batch_size", 32)),
        revision=extra.get("revision"), max_seq_length=extra.get("max_seq_length"))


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
    passages = read_passages(cfg, args.dataset)
    enc = get_encoder(cfg, args.encoder)
    t0 = time.perf_counter()
    vecs = enc.encode_passages([q.text for q in passages])
    secs = time.perf_counter() - t0
    d = _paths(cfg, args.dataset)["index"]
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / f"passage_vectors_{args.encoder}.npy", vecs)
    (d / f"passage_vectors_{args.encoder}.ids.json").write_text(json.dumps([q.passage_id for q in passages]))
    log = {"dataset": args.dataset, "encoder": args.encoder, "model": getattr(enc, "model_name", "hash"), "revision": getattr(enc, "revision", None),
           "n_passages": len(passages), "dim": int(vecs.shape[1]), "seconds": round(secs, 1)}
    try:
        import torch
        if torch.cuda.is_available():
            log.update(gpu=torch.cuda.get_device_name(0), peak_vram_mb=round(torch.cuda.max_memory_allocated() / 2**20, 1))
    except ImportError:
        pass
    m = _paths(cfg)["manifests"]
    m.mkdir(parents=True, exist_ok=True)
    tag = "" if args.dataset == "multioped" else f"{args.dataset}_"
    (m / f"embed_{tag}{args.encoder}.json").write_text(json.dumps(log, indent=2))
    print(json.dumps(log, indent=2))
    return 0


def cmd_build(cfg: dict[str, Any], args: argparse.Namespace) -> int:
    passages = read_passages(cfg, args.dataset)
    r, d = cfg["retrieval"], _paths(cfg, args.dataset)["index"]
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


def load_retriever(cfg: dict[str, Any], encoder_name: str, need_dense: bool,
                   dataset: str = "multioped") -> Retriever:
    r, d = cfg["retrieval"], _paths(cfg, dataset)["index"]
    keys = sorted(os.listdir(d / "bm25"))
    bm25 = {k: BM25Index.load(str(d / "bm25" / k)) for k in keys}
    dense, enc = {}, None
    if need_dense:
        dense = {k: DenseIndex.load(str(d / f"dense_{encoder_name}" / k)) for k in keys}
        enc = get_encoder(cfg, encoder_name)
    proj = cfg.get("project", {})
    return Retriever(read_passages(cfg, dataset), enc, bm25, dense, k_per_partition=r["k_per_partition"],
                     token_budget=r["evidence_token_budget"], rrf_k=r["hybrid_rrf_k"],
                     n_candidates=r["candidates_per_retriever"], corpus_version=str(proj.get("corpus_version")),
                     index_version=str(proj.get("index_version")))


# ------------------------------------------------------------------ retrieve / eval
def cmd_retrieve(cfg: dict[str, Any], args: argparse.Namespace) -> int:
    mode = resolve_mode(cfg, args.mode)
    ret = load_retriever(cfg, args.encoder, mode != "bm25", args.dataset)
    for name, bundle in (("partitioned", ret.retrieve_partitioned(args.query, mode)),
                         ("pooled", ret.retrieve_pooled(args.query, mode))):
        print(f"\n=== {name} ({mode}): k={bundle.k_per_partition} budget={bundle.token_budget} "
              f"used={bundle.actual_tokens} truncated={bundle.truncated}")
        for part, hits in bundle.hits_by_partition.items():
            for h in hits:
                print(f"[{part}] #{h.rank} {h.passage.passage_id} partition={h.passage.partition_id} "
                      f"score={h.score:.4f} :: {h.passage.text[:100]!r}")
    return 0


def _ndcg(rels: list[int], k: int) -> float:  # kept for older imports; see retrieval.evaluation.ndcg
    from perspectivetrace.retrieval.evaluation import ndcg
    return ndcg(rels, k)


def load_queries(path: str | Path, split: str) -> list[dict[str, Any]]:
    """Queries from a frozen manifest (queries.json / queries_neus.json) or a draft CSV."""
    path = Path(path)
    if path.suffix == ".json":
        m = json.loads(path.read_text(encoding="utf-8"))
        key = {"test": "held_out_queries", "dev": "dev_queries"}[split]
        return [q for q in m[key] if q.get("split", split) == split]
    with open(path, encoding="utf-8") as f:
        return [dict(row) for row in csv.DictReader(f) if row["split"] == split]


def default_queries_path(cfg: dict[str, Any], dataset: str) -> Path:
    if dataset == "neus":
        return _paths(cfg)["manifests"] / "queries_neus.json"
    return _paths(cfg)["processed"] / "queries_draft.csv"


def table_name(dataset: str, split: str, mode: str, encoder: str, k: int, frozen: bool) -> str:
    tag = "" if dataset == "multioped" else f"{dataset}_"
    frz = "frozen_" if frozen and dataset == "multioped" else ""
    return f"retrieval_{tag}{frz}{split}_{mode}_{encoder}_k{k}.json"


def run_eval(cfg: dict[str, Any], ret: Retriever, queries: list[dict[str, Any]], *, dataset: str, split: str,
             mode: str, encoder: str, k: int, queries_file: str) -> dict[str, Any]:
    rows = evaluate_queries(ret, queries, mode, k)
    return {"dataset": dataset, "split": split, "mode": mode, "encoder": encoder, "k": k,
            "k_per_partition": ret.k, "token_budget": ret.budget, "partitions": ret.partitions,
            "queries_file": str(queries_file).replace("\\", "/"),
            "corpus_version": ret.corpus_version, "index_version": ret.index_version,
            **summarise(rows, k), "per_query": rows}


def cmd_eval(cfg: dict[str, Any], args: argparse.Namespace) -> int:
    mode = resolve_mode(cfg, args.mode)
    ret = load_retriever(cfg, args.encoder, mode != "bm25", args.dataset)
    qfile = Path(args.queries) if args.queries else default_queries_path(cfg, args.dataset)
    qs = load_queries(qfile, args.split)
    if not qs:
        raise SystemExit(f"no {args.split} queries in {qfile}")
    res = run_eval(cfg, ret, qs, dataset=args.dataset, split=args.split, mode=mode, encoder=args.encoder,
                   k=args.k, queries_file=str(qfile))
    out = Path(cfg["paths"]["artifacts_dir"]) / "tables"
    out.mkdir(parents=True, exist_ok=True)
    name = table_name(args.dataset, args.split, mode, args.encoder, args.k, qfile.suffix == ".json")
    (out / name).write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "per_query"}, indent=2))
    print(f"wrote {out / name}")
    return 0


# ------------------------------------------------------------------ NeuS (E5, 3-way L/C/R)
def cmd_ingest_neus(cfg: dict[str, Any], _args: argparse.Namespace) -> int:
    from perspectivetrace.data.neus import load_neus, select_neus_queries

    c, r, s = cfg["corpus"], cfg["retrieval"], cfg["splits"]
    src = c.get("neus_json", "data/raw/neus_allsides.json")
    if not Path(src).exists():
        raise SystemExit(f"{src} not found: run scripts/get_neus.ps1 (Windows) or scripts/get_neus.sh first")
    src_sha1 = _sha1_file(src)
    if c.get("neus_sha1") and src_sha1 != c["neus_sha1"]:
        raise SystemExit(f"NeuS file SHA-1 {src_sha1} != expected {c['neus_sha1']}; the dataset changed.")
    docs, gold, rep = load_neus(src)
    passages = chunk_corpus(docs, r["passage_tokens"], r["passage_overlap"])
    by_doc = {d.doc_id: d for d in docs}
    bad = [q.passage_id for q in passages if by_doc[q.doc_id].text[q.char_start:q.char_end] != q.text]
    if bad:
        raise SystemExit(f"{len(bad)} passages are not exact slices of their documents, e.g. {bad[:3]}")
    p = _paths(cfg, "neus")
    p["processed"].mkdir(parents=True, exist_ok=True)
    p["manifests"].mkdir(parents=True, exist_ok=True)
    with open(p["processed"] / "documents.jsonl", "w", encoding="utf-8") as f:
        f.writelines(d.model_dump_json() + "\n" for d in docs)
    with open(p["processed"] / "passages.jsonl", "w", encoding="utf-8") as f:
        f.writelines(q.model_dump_json() + "\n" for q in passages)
    with open(p["processed"] / "gold_neus.jsonl", "w", encoding="utf-8") as f:  # evaluation only, never indexed
        f.writelines(json.dumps(asdict(g), ensure_ascii=False) + "\n" for g in gold)

    all_ids_sha1 = _sha1("\n".join(sorted(q.passage_id for q in passages)))
    corpus_version = f"neus-{src_sha1[:8]}-w{r['passage_tokens']}o{r['passage_overlap']}-{all_ids_sha1[:8]}"
    ledger = {
        "dataset": "neus_allsides", "source_file": src, "source_sha1": src_sha1,
        "source_repo": "HLTCHKUST/framing-bias-metric data/naacl2022_filtered_allsides_article.json",
        "stories": rep.stories, "stories_complete": rep.stories_kept, "documents_kept": rep.documents_kept,
        "excluded_empty_body": rep.excluded_empty_body, "excluded_duplicate_text": rep.excluded_duplicate_text,
        "stories_incomplete": rep.stories_incomplete,
        "label_scheme": "ideology_label L/C/R = AllSides OUTLET-level media bias rating of the source. "
                        "Not the article's own stance and not MultiOpEd's A/B. Never merged with MultiOpEd.",
        "gold_fields_not_indexed": ["roundup"],
        "partitions": {part: {"n_passages": sum(q.partition_id == part for q in passages),
                              "n_docs": sum(d.ideology_label == part for d in docs)} for part in ("C", "L", "R")},
        "corpus_version": corpus_version,
        "access": "public GitHub repository; cite Lee et al. (NAACL 2022); do not redistribute the JSON",
    }
    (p["manifests"] / "ledger_neus.json").write_text(json.dumps(ledger, indent=2), encoding="utf-8")
    n_test, n_dev = s.get("neus_n_test_queries", 30), s.get("neus_n_dev_queries", 10)
    rows = select_neus_queries(gold, n_test, n_dev, s.get("selection_seed", 2026))
    manifest = {
        "description": f"NeuS/AllSides 3-way protocol (E5): {n_test} held-out + {n_dev} dev stories, at most one per "
                       "AllSides topic, all three sides present. Query = the AllSides issue headline. "
                       "Partitions L/C/R are outlet lean, not stance.",
        "version": "1.0-neus", "source": f"{ledger['source_repo']} (SHA-1 {src_sha1})",
        "selection": {"seed": s.get("selection_seed", 2026), "rule": "shuffle complete stories, take the first "
                      "story of each unseen topic; test first, then dev"},
        "held_out_queries": [q for q in rows if q["split"] == "test"],
        "dev_queries": [q for q in rows if q["split"] == "dev"],
    }
    (p["manifests"] / "queries_neus.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"stories": rep.stories, "complete": rep.stories_kept, "documents": len(docs),
                      "passages": len(passages), "partitions": ledger["partitions"],
                      "excluded_empty_body": len(rep.excluded_empty_body),
                      "excluded_duplicates": len(rep.excluded_duplicate_text),
                      "queries": {"test": n_test, "dev": n_dev}, "corpus_version": corpus_version}, indent=2))
    return 0


COMMANDS = {"ingest": cmd_ingest, "embed": cmd_embed, "build-indexes": cmd_build,
            "retrieve": cmd_retrieve, "eval-retrieval": cmd_eval, "ingest-neus": cmd_ingest_neus}


def register(sub: argparse._SubParsersAction) -> None:
    """Add corpus/retrieval subcommands to the main CLI parser."""
    enc_help = "bge (default), hash (smoke tests only), or a name under retrieval.extra_encoders"
    mode_help = "default: config retrieval.default_mode"
    for name, help_ in (("ingest", "Load MultiOpEd, chunk, write ledger/stats/draft queries"),
                        ("ingest-neus", "Load NeuS/AllSides (L/C/R), chunk, write ledger and 3-way queries"),
                        ("embed", "Compute passage embeddings"), ("build-indexes", "Build BM25 + FAISS indexes")):
        sp = sub.add_parser(name, help=help_)
        sp.add_argument("--config", default="config.yaml")
        if name in ("embed", "build-indexes"):
            sp.add_argument("--encoder", default="bge", help=enc_help)
            sp.add_argument("--dataset", default="multioped", choices=DATASETS)
    sp = sub.add_parser("retrieve", help="Show partitioned vs pooled hits for a question")
    sp.add_argument("query")
    sp.add_argument("--config", default="config.yaml")
    sp.add_argument("--mode", default=None, choices=MODES, help=mode_help)
    sp.add_argument("--encoder", default="bge", help=enc_help)
    sp.add_argument("--dataset", default="multioped", choices=DATASETS)
    sp = sub.add_parser("eval-retrieval", help="Recall@k, nDCG@k and stance balance on dev/test queries")
    sp.add_argument("--config", default="config.yaml")
    sp.add_argument("--split", default="dev", choices=["dev", "test"])
    sp.add_argument("--mode", default=None, choices=MODES, help=mode_help)
    sp.add_argument("--encoder", default="bge", help=enc_help)
    sp.add_argument("--dataset", default="multioped", choices=DATASETS)
    sp.add_argument("--k", type=int, default=8)
    sp.add_argument("--queries", default=None,
                    help="frozen manifest (.json, e.g. artifacts/manifests/queries.json) or draft CSV "
                         "(default: queries_draft.csv for MultiOpEd, queries_neus.json for NeuS)")


def dispatch(args: argparse.Namespace) -> int | None:
    """Run a corpus/retrieval command, or return None if the command is not ours."""
    fn = COMMANDS.get(args.command)
    return None if fn is None else fn(load_config(args.config), args)
