"""PerspectiveTrace CLI entrypoint."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from perspectivetrace import corpus_cli
from perspectivetrace.benchmark import (
    ALL_SYSTEMS,
    build_paraphrase_verifier,
    load_frozen_queries,
    run_benchmark,
    run_single_system,
)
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
    print(f"Dense embedder : {cfg['retrieval']['dense_model']} (default_mode={corpus_cli.default_mode(cfg)})")
    print(f"NLI model      : {cfg['stance']['nli_model']} (mode={cfg['stance']['scs_mode']})")
    print(f"FLAN-T5 model  : {cfg['provenance']['flan_t5_model']}")
    print("LLM profiles   :")
    for name, prof in profiles.items():
        env_key = prof.get("api_key_env")
        key_status = "local/no-key" if not env_key else ("SET" if os.environ.get(env_key) else "MISSING")
        print(f"  - {name:18s} | {prof['provider']:18s} | {prof['model']:26s} | key={key_status}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="perspectivetrace", description="PerspectiveTrace CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    check_p = sub.add_parser("check-config", help="Validate config.yaml and print hashes/model status.")
    check_p.add_argument("--config", default="config.yaml", help="Path to config.yaml")

    run_p = sub.add_parser("run", help="Run any PerspectiveTrace system or baseline on a single query.")
    run_p.add_argument("query", help="Contested policy or editorial query")
    run_p.add_argument("--query-id", default="q-cli", help="Query identifier for run logging")
    run_p.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    run_p.add_argument("--system", default="perspectivetrace", choices=list(ALL_SYSTEMS))
    run_p.add_argument(
        "--mode",
        default=None,
        choices=["hybrid", "bm25", "dense"],
        help="retrieval mode (default: config retrieval.default_mode)",
    )
    run_p.add_argument("--encoder", default="bge", help="bge, hash (smoke only) or a retrieval.extra_encoders name")
    run_p.add_argument(
        "--dataset",
        default="multioped",
        choices=list(corpus_cli.DATASETS),
        help="corpus to retrieve from (neus / rss_demo need ingest-neus / rss_demo_feed.py first)",
    )
    run_p.add_argument("--output", default="artifacts/runs/cli_runs.jsonl", help="JSONL RunRecord log path")
    run_p.add_argument("--profile", default=None, help="Override llm.active_generator profile for this run")
    run_p.add_argument("--mock-nli", action="store_true", help="Use lightweight mock NLI + mock FLAN-T5")
    run_p.add_argument("--no-paraphrase", action="store_true", help="Skip paraphrase verification fallback")

    bench_p = sub.add_parser("benchmark", help="Run crash-resumable multi-system benchmark over frozen queries.")
    bench_p.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    bench_p.add_argument("--queries", default="artifacts/manifests/queries.json", help="Path to frozen queries JSON")
    bench_p.add_argument("--split", default="dev", choices=["dev", "test"], help="Query split to evaluate")
    bench_p.add_argument(
        "--systems",
        default=",".join(ALL_SYSTEMS),
        help="Comma-separated system IDs (default: all 6 systems)",
    )
    bench_p.add_argument("--repeats", type=int, default=1, help="Number of stochastic repeats per query")
    bench_p.add_argument(
        "--mode",
        default=None,
        choices=["hybrid", "bm25", "dense"],
        help="retrieval mode (default: config retrieval.default_mode)",
    )
    bench_p.add_argument("--encoder", default="bge", help="bge, hash (smoke only) or a retrieval.extra_encoders name")
    bench_p.add_argument("--dataset", default="multioped", choices=list(corpus_cli.DATASETS))
    bench_p.add_argument("--profile", default=None, help="Override llm.active_generator profile uniformly for all systems")
    bench_p.add_argument("--output", default=None, help="Output JSONL RunRecord path")
    bench_p.add_argument("--summary-out", default=None, help="Output JSON summary table path")
    bench_p.add_argument("--limit", type=int, default=None, help="Optional cap on number of queries")
    bench_p.add_argument("--mock-nli", action="store_true", help="Use mock NLI + mock FLAN-T5 (offline smoke test)")
    bench_p.add_argument("--no-paraphrase", action="store_true", help="Skip paraphrase verification fallback")
    bench_p.add_argument(
        "--allow-fallback",
        action="store_true",
        help="Allow silent LLM fallback to fallback_generator (off by default in benchmark for fairness)",
    )

    eval_p = sub.add_parser("evaluate", help="Compute bootstrap CIs, HILT table, human-study stats, and figures.")
    eval_p.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    eval_p.add_argument("--runs", required=True, help="Input RunRecord JSONL file")
    eval_p.add_argument("--output-dir", default="artifacts/tables", help="Directory for output tables")
    eval_p.add_argument("--prefix", default="", help="Filename prefix for saved tables")
    eval_p.add_argument("--human-csv", default=None, help="Optional human_eval_responses.csv path")
    eval_p.add_argument("--compare", nargs="*", default=None, help="Optional label=path.jsonl logs for Extra E6")
    eval_p.add_argument("--figures-dir", default="artifacts/figures", help="Output directory for PNG/PDF figures")
    eval_p.add_argument("--llm-judge", action="store_true", help="Run cross-vendor LLM-as-judge (Extra E7)")
    eval_p.add_argument("--judge-profile", default="gen-proxy-opus", help="Judge LLM profile for Extra E7")
    eval_p.add_argument("--judge-out", default="artifacts/runs/llm_judge.jsonl", help="LLM judge JSONL log")
    eval_p.add_argument("--judge-limit", type=int, default=None, help="Optional cap on reports judged")
    eval_p.add_argument("--mock-nli", action="store_true", help="Use mock NLI for stance divergence scoring")
    eval_p.add_argument("--skip-divergence", action="store_true", help="Skip recomputing stance divergence")
    eval_p.add_argument("--no-figures", action="store_true", help="Skip generating PNG/PDF figures")

    pert_p = sub.add_parser("perturb", help="Run Wallat-style counterfactual faithfulness perturbations (Row 21).")
    pert_p.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    pert_p.add_argument("--runs", required=True, help="Baseline/system RunRecord JSONL to perturb")
    pert_p.add_argument("--passages", default=None, help="Chunked passages JSONL (defaults to processed_dir/passages.jsonl)")
    pert_p.add_argument(
        "--systems",
        default="b1_single_pool,perspectivetrace,a2_no_provenance",
        help="Comma-separated system IDs to perturb",
    )
    pert_p.add_argument("--profile", default=None, help="Generator profile (match original runs for fairness)")
    pert_p.add_argument("--output", default="artifacts/runs/counterfactual.jsonl", help="Output counterfactual JSONL")
    pert_p.add_argument("--summary-out", default="artifacts/tables/counterfactual_summary.json", help="Summary JSON path")
    pert_p.add_argument("--limit", type=int, default=None, help="Optional cap on unique queries to perturb")
    pert_p.add_argument("--encoder", default="bge", help="bge, hash (smoke only) or extra_encoders name")
    pert_p.add_argument("--mock-nli", action="store_true", help="Use lightweight mock NLI + mock FLAN-T5")
    pert_p.add_argument("--no-paraphrase", action="store_true", help="Skip paraphrase verification fallback")

    corpus_cli.register(sub)  # ingest, embed, build-indexes, retrieve, eval-retrieval (Aaditya)
    return parser


def _cmd_run(args: argparse.Namespace) -> int:
    from perspectivetrace.llm import LLMClient
    from perspectivetrace.provenance.nli import DeBERTaNLIScorer

    cfg = load_config(args.config)
    if args.profile:
        cfg.setdefault("llm", {})["active_generator"] = args.profile
    args.mode = corpus_cli.resolve_mode(cfg, args.mode)
    ret = corpus_cli.load_retriever(cfg, args.encoder, args.mode != "bm25", args.dataset)
    llm = LLMClient(cfg)
    nli = DeBERTaNLIScorer(
        model_name=cfg.get("stance", {}).get("nli_model", "cross-encoder/nli-deberta-v3-large"),
        use_mock=args.mock_nli,
    )
    paraphrase_fn = build_paraphrase_verifier(
        cfg,
        encoder=ret.encoder,
        nli_scorer=nli,
        use_mock_aligner=args.mock_nli,
        aligner_device="cpu",
        disable_paraphrase=args.no_paraphrase,
    )

    logger = RunLogger(args.output, cfg)
    record, tool_trace = run_single_system(
        args.system,
        args.query,
        config=cfg,
        retriever=ret,
        llm=llm,
        nli_scorer=nli,
        query_id=args.query_id,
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
        print(f"SCS details              : {'N/A' if args.system == 'b2_neutral_merge' else scs_vals}")
        if last_audit.framing_audit:
            print(f"Framing balance delta    : {last_audit.framing_audit.framing_balance}")
    if record.final_report is not None:
        print("\n=== LEGACY DILEMMA CARD ===")
        print(json.dumps(record.final_report.to_legacy_dilemma_card(), indent=2))
    elif record.attempts and record.attempts[-1].audit_report:
        print("Rejection reasons:", record.attempts[-1].audit_report.rejection_reasons)
    print(f"Trace steps recorded: {len(tool_trace)}")
    return 0 if record.status in {"approved", "failed_audit", "insufficient_evidence"} else 1


def _cmd_benchmark(args: argparse.Namespace) -> int:
    from perspectivetrace.llm import LLMClient
    from perspectivetrace.provenance.nli import DeBERTaNLIScorer

    systems = [s.strip() for s in args.systems.split(",") if s.strip()]
    invalid = [s for s in systems if s not in ALL_SYSTEMS]
    if invalid:
        print(f"ERROR: unknown system(s) {invalid}. Valid: {list(ALL_SYSTEMS)}", file=sys.stderr)
        return 2

    cfg = load_config(args.config)
    if args.profile:
        cfg.setdefault("llm", {})["active_generator"] = args.profile
    args.mode = corpus_cli.resolve_mode(cfg, args.mode)
    queries = load_frozen_queries(args.queries, split=args.split)
    if args.limit is not None:
        queries = queries[: args.limit]

    out_path = args.output or f"artifacts/runs/{args.split}_sweep.jsonl"
    summary_path = args.summary_out or f"artifacts/tables/{args.split}_benchmark_summary.json"

    ret = corpus_cli.load_retriever(cfg, args.encoder, args.mode != "bm25", args.dataset)
    llm = LLMClient(cfg, allow_fallback_default=bool(args.allow_fallback))
    nli = DeBERTaNLIScorer(
        model_name=cfg.get("stance", {}).get("nli_model", "cross-encoder/nli-deberta-v3-large"),
        use_mock=args.mock_nli,
    )
    paraphrase_fn = build_paraphrase_verifier(
        cfg,
        encoder=ret.encoder,
        nli_scorer=nli,
        use_mock_aligner=args.mock_nli,
        aligner_device="cpu",
        disable_paraphrase=args.no_paraphrase,
    )

    summary = run_benchmark(
        config=cfg,
        retriever=ret,
        llm=llm,
        nli_scorer=nli,
        queries=queries,
        systems=systems,
        repeats=args.repeats,
        mode=args.mode,
        output_path=out_path,
        summary_path=summary_path,
        paraphrase_fn=paraphrase_fn,
    )
    print(f"Saved runs to    : {Path(out_path)}")
    print(f"Saved summary to : {Path(summary_path)}")
    for sys_id, stats in summary["systems"].items():
        d = stats["denominators"]
        fp = stats["final_report_provenance"]
        scs = stats["scs"]
        scs_str = "N/A" if scs == "N/A" else f"{scs['mean_scs_nli']} (pos={scs['scs_positive_rate']})"
        print(
            f"  {sys_id:18s} | yield={stats['valid_report_yield']:.2f} ({d['n_approved_reports']}/{d['n_runs']}) "
            f"| grounded={fp['grounded_rate']} | scs={scs_str} | lat={stats['mean_latency_s']}s"
        )
    return 0


def _cmd_evaluate(args: argparse.Namespace) -> int:
    from perspectivetrace.eval import (
        correlate_judge_with_humans,
        evaluate_run_log,
        generate_all_figures,
        run_llm_judge,
    )
    from perspectivetrace.llm import LLMClient
    from perspectivetrace.provenance.nli import DeBERTaNLIScorer
    from perspectivetrace.schemas import RunRecord
    from perspectivetrace.ui.helpers import load_reference_reports

    cfg = load_config(args.config)
    nli = None
    if not args.skip_divergence:
        nli = DeBERTaNLIScorer(
            model_name=cfg.get("stance", {}).get("nli_model", "cross-encoder/nli-deberta-v3-large"),
            use_mock=args.mock_nli,
        )

    compare_logs: dict[str, str] | None = None
    if args.compare:
        compare_logs = {}
        for item in args.compare:
            if "=" not in item:
                print(f"ERROR: --compare expects label=path, got {item!r}", file=sys.stderr)
                return 2
            lbl, path = item.split("=", 1)
            compare_logs[lbl] = path

    refs = load_reference_reports(Path(cfg.get("paths", {}).get("artifacts_dir", "artifacts")) / "reference_reports")
    report = evaluate_run_log(
        args.runs,
        output_dir=args.output_dir,
        prefix=args.prefix,
        nli_scorer=nli,
        reference_reports=refs,
        human_csv=args.human_csv,
        compare_logs=compare_logs,
    )
    records = [
        RunRecord.model_validate_json(l)
        for l in Path(args.runs).read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]

    if not args.no_figures:
        figs = generate_all_figures(
            records,
            report["summary"],
            retrieval_tables_dir=Path(cfg.get("paths", {}).get("artifacts_dir", "artifacts")) / "tables",
            out_dir=args.figures_dir,
        )
        print(f"Saved figures    : {len(figs)} file(s) in {args.figures_dir}")

    if args.llm_judge:
        llm = LLMClient(cfg, allow_fallback_default=False)
        j_recs = run_llm_judge(
            records,
            config=cfg,
            llm=llm,
            judge_profile=args.judge_profile,
            output_jsonl=args.judge_out,
            limit=args.judge_limit,
        )
        judge_summary: dict[str, object] = {"n_judged": len(j_recs), "judge_out": args.judge_out}
        if args.human_csv:
            judge_summary["human_correlation"] = correlate_judge_with_humans(j_recs, args.human_csv)
        j_path = Path(args.output_dir) / f"{args.prefix}llm_judge_summary.json"
        j_path.write_text(json.dumps(judge_summary, indent=2), encoding="utf-8")
        print(f"Saved LLM judge  : {j_path}")

    print(f"Saved eval JSON  : {Path(args.output_dir) / (args.prefix + 'eval_report.json')}")
    print(f"Saved Markdown   : {Path(args.output_dir) / (args.prefix + 'tables.md')}")
    print(f"Saved LaTeX      : {Path(args.output_dir) / (args.prefix + 'tables.tex')}")
    print(f"Saved HILT CSV   : {report['hilt_summary']['csv_path']} ({report['hilt_summary']['total_ungrounded_claims']} claims)")
    return 0


def _cmd_perturb(args: argparse.Namespace) -> int:
    from perspectivetrace.eval import run_counterfactual_suite
    from perspectivetrace.llm import LLMClient
    from perspectivetrace.provenance.nli import DeBERTaNLIScorer
    from perspectivetrace.schemas import Passage, RunRecord

    cfg = load_config(args.config)
    if args.profile:
        cfg.setdefault("llm", {})["active_generator"] = args.profile

    passages_path = Path(
        args.passages or (Path(cfg.get("corpus", {}).get("processed_dir", "data/processed")) / "passages.jsonl")
    )
    corpus_passages = [
        Passage.model_validate_json(l)
        for l in passages_path.read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    records = [
        RunRecord.model_validate_json(l)
        for l in Path(args.runs).read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    systems = tuple(s.strip() for s in args.systems.split(",") if s.strip())

    llm = LLMClient(cfg, allow_fallback_default=False)
    nli = DeBERTaNLIScorer(
        model_name=cfg.get("stance", {}).get("nli_model", "cross-encoder/nli-deberta-v3-large"),
        use_mock=args.mock_nli,
    )
    encoder = None if args.no_paraphrase else corpus_cli.get_encoder(cfg, args.encoder)
    paraphrase_fn = build_paraphrase_verifier(
        cfg,
        encoder=encoder,
        nli_scorer=nli,
        use_mock_aligner=args.mock_nli,
        aligner_device="cpu",
        disable_paraphrase=args.no_paraphrase,
    )
    summary = run_counterfactual_suite(
        records,
        corpus_passages=corpus_passages,
        config=cfg,
        llm=llm,
        nli_scorer=nli,
        paraphrase_fn=paraphrase_fn,
        systems=systems,
        output_jsonl=args.output,
        summary_path=args.summary_out,
        limit=args.limit,
    )
    print(f"Saved counterfactual log : {args.output}")
    print(f"Saved summary            : {args.summary_out}")
    for sys_id, stats in summary["systems"].items():
        print(
            f"  {sys_id:18s} | eligible={stats['n_eligible']}/{stats['total_evaluated']} "
            f"| rem_persist={stats['removal_unsupported_persistence_rate']} "
            f"| swap_final={stats['swap_post_rationalisation_final_rate']} "
            f"| block={stats['swap_auditor_block_rate']}"
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "check-config":
        return _cmd_check_config(args.config)
    if args.command == "run":
        return _cmd_run(args)
    if args.command == "benchmark":
        return _cmd_benchmark(args)
    if args.command == "evaluate":
        return _cmd_evaluate(args)
    if args.command == "perturb":
        return _cmd_perturb(args)
    result = corpus_cli.dispatch(args)
    return 1 if result is None else result


if __name__ == "__main__":
    raise SystemExit(main())
