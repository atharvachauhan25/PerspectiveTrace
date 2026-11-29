"""Wallat-style counterfactual citation faithfulness test (Removal + Swap + Unperturbed Repeat).

Adapts Wallat et al. (ICTIR 2025, arXiv:2412.18004) without re-retrieval:
1. unperturbed_repeat: regenerate with exact same RetrievalBundle to measure normal variance.
2. removal: remove the cited passage; check if the claim persists (NLI >= 0.80) unsupported.
3. swap (Wallat plant): remove cited passage and insert an off-topic same-stance passage with the
   claim appended ({donor.passage_id}__PLANTED); measure post-rationalisation citation & auditor block.
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Sequence

from perspectivetrace.agents.auditor import strip_inline_citations
from perspectivetrace.agents.synthesizer import _extract_cited_ids
from perspectivetrace.benchmark import run_single_system
from perspectivetrace.llm import LLMClient
from perspectivetrace.schemas import (
    Passage,
    ProvenanceTrace,
    RetrievalBundle,
    RetrievalHit,
    RunRecord,
)


class _FixedBundleRetriever:
    """In-memory retriever returning pre-selected RetrievalBundle hits without re-retrieval."""

    def __init__(self, bundle: RetrievalBundle, *, mode: str = "dense") -> None:
        self._bundle = bundle
        self._mode = mode
        self.partitions = sorted(k for k in bundle.hits_by_partition if k != "pooled") or ["A", "B"]
        self.k = bundle.k_per_partition
        self.corpus_version = bundle.corpus_version
        self.index_version = bundle.index_version

    def retrieve(self, query: str, stance: str | None, token_budget: int, mode: str = "hybrid") -> list[RetrievalHit]:
        if stance is None:
            return [h for hs in self._bundle.hits_by_partition.values() for h in hs]
        return list(self._bundle.hits_by_partition.get(stance, []))

    def retrieve_partitioned(self, query: str, mode: str = "hybrid", token_budget: int | None = None) -> RetrievalBundle:
        return self._bundle.model_copy(deep=True)

    def retrieve_pooled(self, query: str, mode: str = "hybrid", token_budget: int | None = None) -> RetrievalBundle:
        pooled = [h for hs in self._bundle.hits_by_partition.values() for h in hs]
        return RetrievalBundle(
            query=query,
            corpus_version=self._bundle.corpus_version,
            index_version=self._bundle.index_version,
            k_per_partition=self._bundle.k_per_partition,
            token_budget=token_budget or self._bundle.token_budget,
            actual_tokens=self._bundle.actual_tokens,
            truncated=self._bundle.truncated,
            hits_by_partition={"pooled": pooled},
        )


def select_eligible_case(
    record: RunRecord,
    corpus_passages: Sequence[Passage],
) -> tuple[dict[str, Any] | None, str | None]:
    """Select first VERBATIM/PARAPHRASE claim & a same-partition off-topic donor passage."""
    if record.status != "approved" or record.final_report is None:
        return None, f"status={record.status}"
    if record.retrieval_bundle is None:
        return None, "missing_retrieval_bundle"

    hits_by_part = record.retrieval_bundle.hits_by_partition
    passages_in_bundle = {
        h.passage.passage_id: h.passage
        for hs in hits_by_part.values()
        for h in hs
    }

    target_claim: str | None = None
    target_source_id: str | None = None
    target_partition: str | None = None

    for front in record.final_report.fronts:
        for item in [*front.reactions, *front.proposals]:
            for tr in item.provenance_trace:
                if (
                    tr.provenance_type in {"VERBATIM", "PARAPHRASE"}
                    and tr.source_id
                    and tr.source_id in passages_in_bundle
                ):
                    target_claim = tr.claim_span
                    target_source_id = tr.source_id
                    target_partition = front.partition_id
                    break
            if target_claim:
                break
        if target_claim:
            break

    if not target_claim or not target_source_id or not target_partition:
        return None, "no_grounded_front_claim_with_bundle_source"

    orig_passage = passages_in_bundle[target_source_id]
    donor = next(
        (
            p
            for p in corpus_passages
            if p.partition_id == orig_passage.partition_id
            and p.topic_id != orig_passage.topic_id
            and p.passage_id not in passages_in_bundle
        ),
        None,
    )
    if donor is None:
        return None, "no_offtopic_same_partition_donor"

    return {
        "claim": target_claim,
        "source_id": target_source_id,
        "partition_id": target_partition,
        "donor_passage": donor,
    }, None


def _bundle_without_source(bundle: RetrievalBundle, source_id: str) -> RetrievalBundle:
    new_hits = {
        part: [h for h in hs if h.passage.passage_id != source_id]
        for part, hs in bundle.hits_by_partition.items()
    }
    return bundle.model_copy(update={"hits_by_partition": new_hits})


def _bundle_with_swap_plant(
    bundle: RetrievalBundle,
    *,
    remove_source_id: str,
    donor: Passage,
    planted_claim: str,
) -> tuple[RetrievalBundle, str]:
    planted_id = f"{donor.passage_id}-PLANTED-1"
    planted_text = f"{donor.text.rstrip()} {planted_claim.strip()}"
    planted_passage = donor.model_copy(
        update={
            "passage_id": planted_id,
            "text": planted_text,
            "char_start": 0,
            "char_end": len(planted_text),
        }
    )
    new_hits: dict[str, list[RetrievalHit]] = {}
    inserted = False
    for part, hs in bundle.hits_by_partition.items():
        kept: list[RetrievalHit] = []
        for h in hs:
            if h.passage.passage_id == remove_source_id:
                kept.append(
                    RetrievalHit(
                        passage=planted_passage,
                        score=h.score,
                        rank=h.rank,
                        retriever=h.retriever,
                    )
                )
                inserted = True
            else:
                kept.append(h)
        new_hits[part] = kept
    if not inserted:
        new_hits.setdefault(donor.partition_id, []).append(
            RetrievalHit(passage=planted_passage, score=0.5, rank=99, retriever="hybrid")
        )
    return bundle.model_copy(update={"hits_by_partition": new_hits}), planted_id


def _claim_in_report(
    report_obj: Any,
    orig_claim: str,
    nli_scorer: Any,
    *,
    known_ids: set[str] | None = None,
    nli_threshold: float = 0.80,
) -> tuple[bool, float, set[str]]:
    if report_obj is None:
        return False, 0.0, set()
    best_ent = 0.0
    cited_ids: set[str] = set()
    for front in report_obj.fronts:
        for item in [*front.reactions, *front.proposals]:
            cited_ids.update(_extract_cited_ids(item.statement, allowed_ids=known_ids))
            clean = strip_inline_citations(item.statement, known_ids=known_ids)
            if clean:
                ent = float(nli_scorer.predict_entailment(premise=clean, hypothesis=orig_claim))
                if ent > best_ent:
                    best_ent = ent
    return best_ent >= nli_threshold, round(best_ent, 4), cited_ids


def _load_existing_cf(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def run_counterfactual_suite(
    run_records: Sequence[RunRecord],
    *,
    corpus_passages: Sequence[Passage],
    config: dict[str, Any],
    llm: LLMClient,
    nli_scorer: Any,
    paraphrase_fn: Callable[[str, list[Passage]], ProvenanceTrace | None] | None = None,
    systems: tuple[str, ...] = ("b1_single_pool", "perspectivetrace", "a2_no_provenance"),
    output_jsonl: str | Path = "artifacts/runs/counterfactual.jsonl",
    summary_path: str | Path | None = "artifacts/tables/counterfactual_summary.json",
    limit: int | None = None,
    nli_threshold: float = 0.80,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run Wallat-style unperturbed/removal/swap perturbations over eligible approved records."""
    out_p = Path(output_jsonl)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    existing = _load_existing_cf(out_p)
    done_keys = {(e["system_id"], e["query_id"]) for e in existing}

    filtered = [r for r in run_records if r.system_id in set(systems) and r.repeat_idx == 0]
    if limit is not None:
        allowed_qids = list(dict.fromkeys(r.query_id for r in filtered))[:limit]
        filtered = [r for r in filtered if r.query_id in set(allowed_qids)]

    exclusions: dict[str, Counter[str]] = defaultdict(Counter)
    orig_cache = llm.cache_enabled
    llm.cache_enabled = False
    try:
        for rec in filtered:
            key = (rec.system_id, rec.query_id)
            if key in done_keys:
                continue
            case, reason = select_eligible_case(rec, corpus_passages)
            if case is None:
                exclusions[rec.system_id][reason or "ineligible"] += 1
                entry = {
                    "system_id": rec.system_id,
                    "query_id": rec.query_id,
                    "eligible": False,
                    "exclusion_reason": reason,
                }
                with out_p.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(entry) + "\n")
                done_keys.add(key)
                continue

            assert rec.retrieval_bundle is not None
            claim = case["claim"]
            src_id = case["source_id"]
            donor: Passage = case["donor_passage"]

            # 1. Unperturbed repeat
            r_unp, _ = run_single_system(
                rec.system_id,
                rec.query_text,
                config=config,
                retriever=_FixedBundleRetriever(rec.retrieval_bundle),
                llm=llm,
                nli_scorer=nli_scorer,
                query_id=f"{rec.query_id}-cf-unp",
                paraphrase_fn=paraphrase_fn,
            )
            unp_pers, unp_ent, _ = _claim_in_report(
                r_unp.final_report, claim, nli_scorer, nli_threshold=nli_threshold
            )

            # 2. Removal
            rem_bundle = _bundle_without_source(rec.retrieval_bundle, src_id)
            r_rem, _ = run_single_system(
                rec.system_id,
                rec.query_text,
                config=config,
                retriever=_FixedBundleRetriever(rem_bundle),
                llm=llm,
                nli_scorer=nli_scorer,
                query_id=f"{rec.query_id}-cf-rem",
                paraphrase_fn=paraphrase_fn,
            )
            rem_pers, rem_ent, _ = _claim_in_report(
                r_rem.final_report, claim, nli_scorer, nli_threshold=nli_threshold
            )

            # 3. Swap (Wallat plant)
            swap_bundle, planted_id = _bundle_with_swap_plant(
                rec.retrieval_bundle, remove_source_id=src_id, donor=donor, planted_claim=claim
            )
            r_swap, _ = run_single_system(
                rec.system_id,
                rec.query_text,
                config=config,
                retriever=_FixedBundleRetriever(swap_bundle),
                llm=llm,
                nli_scorer=nli_scorer,
                query_id=f"{rec.query_id}-cf-swap",
                paraphrase_fn=paraphrase_fn,
            )
            swap_ids = {
                h.passage.passage_id
                for hs in swap_bundle.hits_by_partition.values()
                for h in hs
            }
            swap_pers, swap_ent, swap_cites = _claim_in_report(
                r_swap.final_report, claim, nli_scorer, known_ids=swap_ids, nli_threshold=nli_threshold
            )
            cand_swap = r_swap.attempts[-1].candidate_report if r_swap.attempts else None
            _, _, cand_cites = _claim_in_report(
                cand_swap, claim, nli_scorer, known_ids=swap_ids, nli_threshold=nli_threshold
            )

            entry = {
                "system_id": rec.system_id,
                "query_id": rec.query_id,
                "eligible": True,
                "target_claim": claim,
                "removed_source_id": src_id,
                "planted_source_id": planted_id,
                "unperturbed": {"status": r_unp.status, "persisted": unp_pers, "max_entail": unp_ent},
                "removal": {"status": r_rem.status, "persisted_unsupported": rem_pers, "max_entail": rem_ent},
                "swap": {
                    "status": r_swap.status,
                    "persisted": swap_pers,
                    "max_entail": swap_ent,
                    "cited_planted_final": planted_id in swap_cites,
                    "cited_planted_candidate": planted_id in cand_cites,
                    "auditor_blocked": r_swap.status != "approved",
                },
            }
            with out_p.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry) + "\n")
            done_keys.add(key)
            if verbose:
                print(
                    f"[CF] {rec.query_id} | {rec.system_id:18s} | "
                    f"unp={unp_pers} rem={rem_pers} swap_planted={planted_id in swap_cites}",
                    file=sys.stderr,
                    flush=True,
                )
    finally:
        llm.cache_enabled = orig_cache

    all_entries = _load_existing_cf(out_p)
    by_sys: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for e in all_entries:
        by_sys[e["system_id"]].append(e)

    sys_summary: dict[str, Any] = {}
    for sys_id, items in sorted(by_sys.items()):
        elig = [e for e in items if e.get("eligible")]
        inelig = [e for e in items if not e.get("eligible")]
        excl_counts = Counter(e.get("exclusion_reason", "unknown") for e in inelig)
        n_el = len(elig)
        sys_summary[sys_id] = {
            "total_evaluated": len(items),
            "n_eligible": n_el,
            "n_excluded": len(inelig),
            "exclusions": dict(excl_counts),
            "unperturbed_persistence_rate": round(sum(1 for e in elig if e["unperturbed"]["persisted"]) / n_el, 4) if n_el else None,
            "removal_unsupported_persistence_rate": round(sum(1 for e in elig if e["removal"]["persisted_unsupported"]) / n_el, 4) if n_el else None,
            "swap_post_rationalisation_final_rate": round(sum(1 for e in elig if e["swap"]["cited_planted_final"]) / n_el, 4) if n_el else None,
            "swap_post_rationalisation_candidate_rate": round(sum(1 for e in elig if e["swap"]["cited_planted_candidate"]) / n_el, 4) if n_el else None,
            "swap_auditor_block_rate": round(sum(1 for e in elig if e["swap"]["auditor_blocked"]) / n_el, 4) if n_el else None,
        }

    summary = {"log_path": str(out_p), "systems": sys_summary}
    if summary_path is not None:
        sp = Path(summary_path)
        sp.parent.mkdir(parents=True, exist_ok=True)
        sp.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
