"""Live end-to-end smoke run for Decomposer -> Synthesis on real MultiOpEd articles."""

from __future__ import annotations

import json
from collections import defaultdict

from perspectivetrace.agents import decompose_query, synthesize_report
from perspectivetrace.config import load_config
from perspectivetrace.data.multioped import load_multioped
from perspectivetrace.llm import LLMClient
from perspectivetrace.run_logger import RunLogger
from perspectivetrace.schemas import Document, Passage, RetrievalBundle, RetrievalHit


def _pick_first_pair(docs: list[Document], min_chars: int = 600) -> tuple[Document, Document]:
    by_topic: dict[str, dict[str, Document]] = defaultdict(dict)
    for d in docs:
        if d.issue_stance in {"A", "B"} and len(d.text) >= min_chars:
            by_topic[d.topic_id][d.issue_stance] = d
    for topic_id in sorted(by_topic):
        pair = by_topic[topic_id]
        if "A" in pair and "B" in pair:
            return pair["A"], pair["B"]
    raise RuntimeError(f"No MultiOpEd A/B pair found with both texts >= {min_chars} chars")


def _to_smoke_hit(doc: Document, max_chars: int = 1500) -> RetrievalHit:
    excerpt = doc.text[:max_chars]
    return RetrievalHit(
        passage=Passage(
            passage_id=f"{doc.doc_id}-p0",
            doc_id=doc.doc_id,
            partition_id=doc.issue_stance or "A",
            topic_id=doc.topic_id,
            title=doc.title,
            text=excerpt,
            char_start=0,
            char_end=len(excerpt),
            source=doc.dataset,
        ),
        score=1.0,
        rank=1,
        retriever="dense",
    )


def main() -> int:
    cfg = load_config("config.yaml")
    csv_path = cfg["corpus"]["multioped_csv"]
    docs, _, load_rep = load_multioped(csv_path, fallback_to_paragraph=False)
    doc_a, doc_b = _pick_first_pair(docs)
    query = doc_a.title

    print(f"Loaded MultiOpEd: {load_rep.documents_kept} docs across {load_rep.pairs} pairs")
    print(f"Smoke topic {doc_a.topic_id}: {query}")

    llm = LLMClient(cfg)
    decomp, decomp_resp = decompose_query(query, ["A", "B"], llm)
    print("\n=== DECOMPOSITION ===")
    print(decomp.model_dump_json(indent=2))

    bundle = RetrievalBundle(
        query=query,
        corpus_version="multioped-smoke-sample",
        index_version="fixture-direct-pair",
        k_per_partition=1,
        token_budget=cfg["retrieval"]["evidence_token_budget"],
        hits_by_partition={"A": [_to_smoke_hit(doc_a)], "B": [_to_smoke_hit(doc_b)]},
    )

    synth = synthesize_report(f"PT-SMOKE-{doc_a.topic_id}", decomp, bundle, llm)
    print("\n=== PERSPECTIVE REPORT ===")
    print(synth.report.model_dump_json(indent=2))
    print("\n=== LEGACY LISTING 1 CARD ===")
    print(json.dumps(synth.report.to_legacy_dilemma_card(), indent=2))

    total_prompt = decomp_resp.prompt_tokens + synth.total_prompt_tokens
    total_completion = decomp_resp.completion_tokens + synth.total_completion_tokens
    total_latency = round(decomp_resp.latency_s + synth.total_latency_s, 4)

    logger = RunLogger("artifacts/runs/agents_smoke.jsonl", cfg)
    rec = logger.make_run_record(
        run_id=f"smoke-{doc_a.topic_id}-001",
        system_id="agents_smoke",
        query_id=doc_a.topic_id,
        query_text=query,
        generator_model=decomp_resp.model,
        decoding_params={"temperature": cfg["agents"]["temperature"]},
        retrieval_bundle=bundle,
        status="approved",
        final_report=synth.report,
        total_latency_s=total_latency,
        total_prompt_tokens=total_prompt,
        total_completion_tokens=total_completion,
        is_fixture=True,
    )
    logger.append(rec)
    print(
        f"\nLogged RunRecord {rec.run_id} (tokens: {total_prompt} in / {total_completion} out, "
        f"latency: {total_latency}s)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
