"""PerspectiveTrace CLI entrypoint."""

from __future__ import annotations

import argparse
import json
import os
import sys

from perspectivetrace import corpus_cli
from perspectivetrace.config import compute_config_hash, load_config
from perspectivetrace.run_logger import RunLogger, get_git_revision


def _cmd_check_config(config_path: str) -> int:
    cfg = load_config(config_path)
    cfg_hash = compute_config_hash(cfg)
    llm_cfg = cfg.get("llm", {})
    active = llm_cfg.get("active_generator")
    profiles = llm_cfg.get("profiles", {})
    if active not in profiles:
        print(f"ERROR: active_generator {active!r} not in llm.profiles", file=sys.stderr)
        return 1

    print(f"Project        : {cfg['project']['name']} v{cfg['project']['version']}")
    print(f"Config path    : {config_path}")
    print(f"Config SHA-256 : {cfg_hash}")
    print(f"Git revision   : {get_git_revision()}")
    print(f"Active LLM     : {active} -> {profiles[active]['model']} ({profiles[active]['provider']})")
    print(f"Fallback LLM   : {llm_cfg.get('fallback_generator')}")
    print(f"Dense embedder : {cfg['retrieval']['dense_model']}")
    print(f"NLI model      : {cfg['stance']['nli_model']} (mode={cfg['stance']['scs_mode']})")
    print(f"FLAN-T5 model  : {cfg['provenance']['flan_t5_model']}")
    print("LLM profiles   :")
    for name, prof in profiles.items():
        env_key = prof.get("api_key_env")
        key_status = "local/no-key" if not env_key else ("SET" if os.environ.get(env_key) else "MISSING")
        print(f"  - {name:16s} | {prof['provider']:6s} | {prof['model']:26s} | key={key_status}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="perspectivetrace", description="PerspectiveTrace CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    check_p = sub.add_parser("check-config", help="Validate config.yaml and print hashes/model status.")
    check_p.add_argument("--config", default="config.yaml", help="Path to config.yaml")

    run_p = sub.add_parser("run", help="Run the end-to-end PerspectiveTrace LangGraph pipeline on a query.")
    run_p.add_argument("query", help="Contested policy or editorial query")
    run_p.add_argument("--query-id", default="q-cli", help="Query identifier for run logging")
    run_p.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    run_p.add_argument(
        "--system",
        default="perspectivetrace",
        choices=["perspectivetrace", "a1_no_partition", "a2_no_provenance", "a3_strict_scs"],
    )
    run_p.add_argument("--mode", default=None, choices=["hybrid", "bm25", "dense"],
                       help="retrieval mode (default: config retrieval.default_mode)")
    run_p.add_argument("--encoder", default="bge", help="bge, hash (smoke only) or a retrieval.extra_encoders name")
    run_p.add_argument("--dataset", default="multioped", choices=list(corpus_cli.DATASETS),
                       help="corpus to retrieve from (neus / rss_demo need ingest-neus / rss_demo_feed.py first)")
    run_p.add_argument("--output", default="artifacts/runs/cli_runs.jsonl", help="JSONL RunRecord log path")
    run_p.add_argument("--mock-nli", action="store_true", help="Use lightweight mock NLI instead of DeBERTa")
    run_p.add_argument("--no-paraphrase", action="store_true", help="Skip dense cosine paraphrase fallback")

    corpus_cli.register(sub)  # ingest, embed, build-indexes, retrieve, eval-retrieval (Aaditya)
    return parser


def _cmd_run(args: argparse.Namespace) -> int:
    from perspectivetrace.agents import make_paraphrase_verifier, run_pipeline
    from perspectivetrace.llm import LLMClient
    from perspectivetrace.provenance.nli import DeBERTaNLIScorer

    cfg = load_config(args.config)
    args.mode = corpus_cli.resolve_mode(cfg, args.mode)
    ret = corpus_cli.load_retriever(cfg, args.encoder, args.mode != "bm25", args.dataset)
    llm = LLMClient(cfg)
    nli = DeBERTaNLIScorer(
        model_name=cfg.get("stance", {}).get("nli_model", "cross-encoder/nli-deberta-v3-large"),
        use_mock=args.mock_nli,
    )
    prov_cfg = cfg.get("provenance", {})
    paraphrase_fn = None
    if not args.no_paraphrase and ret.encoder is not None:
        paraphrase_fn = make_paraphrase_verifier(
            ret.encoder,
            nli,
            cos_threshold=float(prov_cfg.get("paraphrase_cosine_threshold", 0.82)),
            nli_threshold=float(prov_cfg.get("paraphrase_nli_threshold", 0.50)),
        )

    logger = RunLogger(args.output, cfg)
    record, tool_trace = run_pipeline(
        args.query,
        config=cfg,
        retriever=ret,
        llm=llm,
        nli_scorer=nli,
        query_id=args.query_id,
        system_id=args.system,
        mode=args.mode,
        paraphrase_fn=paraphrase_fn,
        logger=logger,
    )

    print(f"Run ID   : {record.run_id}")
    print(f"Status   : {record.status} (attempts={len(record.attempts)}, latency={record.total_latency_s}s)")
    print(f"Tokens   : {record.total_prompt_tokens} in / {record.total_completion_tokens} out")
    print(f"Log file : {args.output}")
    if record.error_message:
        print(f"Error    : {record.error_message}", file=sys.stderr)
    if record.attempts and record.attempts[-1].audit_report:
        last_audit = record.attempts[-1].audit_report
        counts = {"VERBATIM": 0, "PARAPHRASE": 0, "UNGROUNDED": 0}
        for t in last_audit.provenance_traces:
            counts[t.provenance_type] = counts.get(t.provenance_type, 0) + 1
        scs_vals = [(s.position_id, s.assigned_partition, s.scs_nli, s.status) for s in last_audit.scs_details]
        print(f"Provenance (last attempt): {counts}")
        print(f"SCS details              : {scs_vals}")
        if last_audit.framing_audit:
            print(f"Framing balance delta    : {last_audit.framing_audit.framing_balance}")
    if record.final_report is not None:
        print("\n=== LEGACY DILEMMA CARD ===")
        print(json.dumps(record.final_report.to_legacy_dilemma_card(), indent=2))
    elif record.attempts and record.attempts[-1].audit_report:
        print("Rejection reasons:", record.attempts[-1].audit_report.rejection_reasons)
    print(f"Trace steps recorded: {len(tool_trace)}")
    return 0 if record.status in {"approved", "failed_audit", "insufficient_evidence"} else 1


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "check-config":
        return _cmd_check_config(args.config)
    if args.command == "run":
        return _cmd_run(args)
    result = corpus_cli.dispatch(args)
    return 1 if result is None else result


if __name__ == "__main__":
    raise SystemExit(main())
