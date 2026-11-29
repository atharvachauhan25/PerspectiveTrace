"""Offline unit tests for Baselines B1/B2, ParaphraseVerifier wiring, and crash-resumable benchmark."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from perspectivetrace.baselines import run_b1_single_pool, run_b2_neutral_merge
from perspectivetrace.benchmark import (
    ALL_SYSTEMS,
    build_paraphrase_verifier,
    load_frozen_queries,
    run_benchmark,
    summarize_runs,
)
from perspectivetrace.cli import build_parser
from perspectivetrace.config import load_config
from perspectivetrace.llm import LLMResponse
from perspectivetrace.provenance.nli import DeBERTaNLIScorer
from perspectivetrace.provenance.paraphrase import MockDenseEncoder
from perspectivetrace.run_logger import RunLogger
from perspectivetrace.schemas import Passage, RetrievalBundle, RetrievalHit


class _FakeRetriever:
    partitions = ["A", "B"]
    k = 2
    corpus_version = "test-v1"
    index_version = "idx-v1"

    def __init__(self, hits_by_part: dict[str, list[RetrievalHit]]) -> None:
        self._hits = hits_by_part

    def retrieve(self, query: str, stance: str | None, token_budget: int, mode: str = "hybrid") -> list[RetrievalHit]:
        if stance is None:
            return [h for hs in self._hits.values() for h in hs]
        return list(self._hits.get(stance, []))

    def retrieve_partitioned(self, query: str, mode: str = "hybrid", token_budget: int | None = None) -> RetrievalBundle:
        return RetrievalBundle(
            query=query,
            corpus_version=self.corpus_version,
            index_version=self.index_version,
            k_per_partition=self.k,
            token_budget=token_budget or 2400,
            hits_by_partition={k: list(v) for k, v in self._hits.items()},
        )

    def retrieve_pooled(self, query: str, mode: str = "hybrid", token_budget: int | None = None) -> RetrievalBundle:
        pooled = [h for hs in self._hits.values() for h in hs]
        return RetrievalBundle(
            query=query,
            corpus_version=self.corpus_version,
            index_version=self.index_version,
            k_per_partition=self.k,
            token_budget=token_budget or 2400,
            hits_by_partition={"pooled": pooled},
        )


class _ScriptedLLM:
    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []
        self.cache_enabled = True

    def chat(self, messages: list[dict[str, Any]], **kwargs: Any) -> LLMResponse:
        self.calls.append({"messages": messages, "cache_enabled": self.cache_enabled, **kwargs})
        content = self._responses.pop(0) if self._responses else "{}"
        return LLMResponse(
            content=content,
            tool_calls=[],
            model="qwen/qwen3.8-27b",
            profile="gen-groq-qwen",
            prompt_tokens=100,
            completion_tokens=40,
            latency_s=0.1,
            cached=False,
            used_fallback=False,
        )


def _sample_hits() -> dict[str, list[RetrievalHit]]:
    p_a = Passage(
        passage_id="P-A-1",
        doc_id="D-A-1",
        partition_id="A",
        topic_id="t1",
        title="Pro Carbon Tax Editorial",
        text="Economists argue that a federal carbon tax reduces greenhouse gas emissions rapidly while funding household rebates.",
        char_start=0,
        char_end=114,
        source="multioped",
    )
    p_b = Passage(
        passage_id="P-B-1",
        doc_id="D-B-1",
        partition_id="B",
        topic_id="t1",
        title="Against Carbon Tax Editorial",
        text="Critics warn that a carbon tax raises energy bills for working families and slows regional industrial growth.",
        char_start=0,
        char_end=109,
        source="multioped",
    )
    return {
        "A": [RetrievalHit(passage=p_a, score=0.9, rank=1, retriever="hybrid")],
        "B": [RetrievalHit(passage=p_b, score=0.88, rank=1, retriever="hybrid")],
    }


def test_b1_single_pool_runs_offline_audit_and_logs(tmp_path: Path) -> None:
    cfg = load_config("config.yaml")
    ret = _FakeRetriever(_sample_hits())
    nli = DeBERTaNLIScorer(use_mock=True)
    b1_json = json.dumps(
        {
            "query_topic": "Should a federal carbon tax be enacted?",
            "neutral_framing": "Commentators debate whether a carbon tax effectively reduces emissions or raises household energy bills.",
            "fronts": [
                {
                    "front_id": "FRONT-A",
                    "partition_id": "A",
                    "stance_label": "Supports carbon tax",
                    "reactions": [
                        {
                            "item_id": "R-A-01",
                            "statement": "Economists argue that a federal carbon tax reduces greenhouse gas emissions rapidly [P-A-1].",
                            "projected_consequence": None,
                            "consequence_source_id": None,
                        }
                    ],
                    "proposals": [],
                    "proposal_status": "no_proposal_found_in_retrieved_evidence",
                },
                {
                    "front_id": "FRONT-B",
                    "partition_id": "B",
                    "stance_label": "Opposes carbon tax",
                    "reactions": [
                        {
                            "item_id": "R-B-01",
                            "statement": "Critics warn that a carbon tax raises energy bills for working families [P-B-1].",
                            "projected_consequence": None,
                            "consequence_source_id": None,
                        }
                    ],
                    "proposals": [],
                    "proposal_status": "no_proposal_found_in_retrieved_evidence",
                },
            ],
        }
    )
    llm = _ScriptedLLM([b1_json])
    logger = RunLogger(tmp_path / "b1.jsonl", cfg)

    rec, _ = run_b1_single_pool(
        "Should a federal carbon tax be enacted?",
        config=cfg,
        retriever=ret,
        llm=llm,  # type: ignore[arg-type]
        nli_scorer=nli,
        query_id="q1",
        logger=logger,
    )
    assert rec.status == "approved"
    assert rec.final_report is not None
    assert len(rec.attempts) == 1
    audit = rec.attempts[0].audit_report
    assert audit is not None
    assert len(audit.provenance_traces) == 2
    assert all(t.provenance_type == "VERBATIM" for t in audit.provenance_traces)
    assert len(audit.scs_details) == 2
    assert len(logger.load_all()) == 1


def test_b2_neutral_merge_has_empty_fronts_and_na_option_metrics(tmp_path: Path) -> None:
    cfg = load_config("config.yaml")
    ret = _FakeRetriever(_sample_hits())
    nli = DeBERTaNLIScorer(use_mock=True)
    b2_json = json.dumps(
        {
            "neutral_summary": (
                "Economists argue that a federal carbon tax reduces greenhouse gas emissions rapidly [P-A-1]. "
                "Critics warn that a carbon tax raises energy bills for working families [P-B-1]."
            )
        }
    )
    llm = _ScriptedLLM([b2_json])
    logger = RunLogger(tmp_path / "b2.jsonl", cfg)

    rec, _ = run_b2_neutral_merge(
        "Should a federal carbon tax be enacted?",
        config=cfg,
        retriever=ret,
        llm=llm,  # type: ignore[arg-type]
        nli_scorer=nli,
        query_id="q1",
        logger=logger,
    )
    assert rec.status == "approved"
    assert rec.final_report is not None
    assert rec.final_report.fronts == []
    audit = rec.attempts[0].audit_report
    assert audit is not None
    assert audit.scs_details == []
    assert len(audit.provenance_traces) == 2
    assert all(t.provenance_type == "VERBATIM" for t in audit.provenance_traces)

    summary = summarize_runs([rec], nli_scorer=nli)
    b2_stats = summary["systems"]["b2_neutral_merge"]
    assert b2_stats["scs"] == "N/A"
    assert b2_stats["stance_divergence"] == "N/A"
    assert b2_stats["final_report_provenance"]["verbatim_rate"] == 1.0


def test_benchmark_crash_resume_and_cache_policy(tmp_path: Path) -> None:
    cfg = load_config("config.yaml")
    ret = _FakeRetriever(_sample_hits())
    nli = DeBERTaNLIScorer(use_mock=True)
    out_jsonl = tmp_path / "bench.jsonl"
    summary_json = tmp_path / "summary.json"
    b2_payload = json.dumps(
        {
            "neutral_summary": "Economists argue that a federal carbon tax reduces greenhouse gas emissions rapidly [P-A-1]."
        }
    )
    queries = [{"query_id": "q1", "query": "Should a federal carbon tax be enacted?"}]

    # First run: repeats=1
    llm1 = _ScriptedLLM([b2_payload])
    s1 = run_benchmark(
        config=cfg,
        retriever=ret,
        llm=llm1,  # type: ignore[arg-type]
        nli_scorer=nli,
        queries=queries,
        systems=["b2_neutral_merge"],
        repeats=1,
        output_path=out_jsonl,
        summary_path=summary_json,
        verbose=False,
    )
    assert s1["benchmark_meta"]["executed_this_invocation"] == 1
    assert s1["benchmark_meta"]["skipped_cached_runs"] == 0
    assert llm1.calls[0]["cache_enabled"] is True

    # Resume with repeats=2: repeat 0 is skipped, repeat 1 runs with cache_enabled=False
    llm2 = _ScriptedLLM([b2_payload])
    s2 = run_benchmark(
        config=cfg,
        retriever=ret,
        llm=llm2,  # type: ignore[arg-type]
        nli_scorer=nli,
        queries=queries,
        systems=["b2_neutral_merge"],
        repeats=2,
        output_path=out_jsonl,
        summary_path=summary_json,
        verbose=False,
    )
    assert s2["benchmark_meta"]["skipped_cached_runs"] == 1
    assert s2["benchmark_meta"]["executed_this_invocation"] == 1
    assert len(llm2.calls) == 1
    assert llm2.calls[0]["cache_enabled"] is False
    assert s2["systems"]["b2_neutral_merge"]["denominators"]["n_runs"] == 2
    assert summary_json.exists()


def test_real_frozen_queries_and_paraphrase_verifier_wiring() -> None:
    dev = load_frozen_queries("artifacts/manifests/queries.json", split="dev")
    test = load_frozen_queries("artifacts/manifests/queries.json", split="test")
    assert len(dev) == 10
    assert len(test) == 30

    cfg = load_config("config.yaml")
    nli = DeBERTaNLIScorer(use_mock=True)
    fn = build_paraphrase_verifier(
        cfg,
        encoder=MockDenseEncoder(),
        nli_scorer=nli,
        use_mock_aligner=True,
    )
    assert callable(fn)

    parser = build_parser()
    parsed = parser.parse_args(["benchmark", "--split", "dev", "--repeats", "1"])
    assert parsed.command == "benchmark"
    assert set(parsed.systems.split(",")) == set(ALL_SYSTEMS)


def test_split_claims_preserves_abbreviations() -> None:
    from perspectivetrace.agents.auditor import split_claims

    s1 = 'The author states that "Gov. Brown signed the bill into law." [P-A-1]'
    assert split_claims(s1) == ['The author states that "Gov. Brown signed the bill into law."']

    s2 = "Justices revisited the Roe v. Wade decision in U.S. federal court. Critics disagreed. [P-B-1]"
    assert split_claims(s2) == [
        "Justices revisited the Roe v. Wade decision in U.S. federal court.",
        "Critics disagreed.",
    ]


def test_llm_client_anthropic_messages_branch(monkeypatch: Any, tmp_path: Path) -> None:
    import httpx
    from perspectivetrace.llm import LLMClient

    cfg = load_config("config.yaml")
    cfg["paths"]["cache_dir"] = str(tmp_path / "cache")
    monkeypatch.setenv("HERMES_CUSTOM_API_ETFBIT_NET_API_KEY", "dummy-test-key")

    captured: dict[str, Any] = {}

    class _FakeResp:
        status_code = 200
        text = "{}"

        def json(self) -> dict[str, Any]:
            return {
                "content": [{"type": "text", "text": '{"ok": true}'}],
                "usage": {"input_tokens": 12, "output_tokens": 5},
            }

    def _fake_post(url: str, *, json: dict[str, Any], headers: dict[str, str], timeout: float) -> _FakeResp:
        captured["url"] = url
        captured["payload"] = json
        captured["headers"] = headers
        return _FakeResp()

    monkeypatch.setattr(httpx, "post", _fake_post)

    client = LLMClient(cfg, allow_fallback_default=False)
    resp = client.chat(
        [
            {"role": "system", "content": "Return JSON only."},
            {"role": "user", "content": "Ping"},
        ],
        profile="gen-proxy-sol",
        json_mode=True,
        use_cache=False,
    )
    assert resp.content == '{"ok": true}'
    assert resp.model == "gpt-6-sol"
    assert resp.prompt_tokens == 12
    assert resp.completion_tokens == 5
    assert captured["url"] == "https://api.etfbit.net/v1/messages"
    assert captured["payload"]["system"] == "Return JSON only."
    assert captured["payload"]["messages"] == [{"role": "user", "content": "Ping"}]
    assert captured["headers"]["x-api-key"] == "dummy-test-key"
