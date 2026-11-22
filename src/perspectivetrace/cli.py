"""PerspectiveTrace CLI entrypoint."""

from __future__ import annotations

import argparse
import os
import sys

from perspectivetrace import corpus_cli
from perspectivetrace.config import compute_config_hash, load_config
from perspectivetrace.run_logger import get_git_revision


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
    corpus_cli.register(sub)  # ingest, embed, build-indexes, retrieve, eval-retrieval (Aaditya)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "check-config":
        return _cmd_check_config(args.config)
    result = corpus_cli.dispatch(args)
    return 1 if result is None else result


if __name__ == "__main__":
    raise SystemExit(main())
