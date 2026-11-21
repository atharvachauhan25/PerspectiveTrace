"""JSONL run-record logger with config-hash and git-revision provenance."""

from __future__ import annotations

import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from perspectivetrace.config import compute_config_hash
from perspectivetrace.schemas import (
    AttemptRecord,
    PerspectiveReport,
    RetrievalBundle,
    RunRecord,
)


def get_git_revision(repo_root: str | Path = ".") -> str:
    """Return short HEAD hash plus '-dirty' if modified, or 'uncommitted' when no HEAD exists."""
    try:
        head = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )
        if head.returncode != 0 or not head.stdout.strip():
            return "uncommitted"
        rev = head.stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )
        if dirty.returncode == 0 and dirty.stdout.strip():
            return f"{rev}-dirty"
        return rev
    except OSError:
        return "unknown"


class RunLogger:
    """Append-only JSONL run logger supporting crash-resumable batch execution."""

    def __init__(self, log_path: str | Path, config: dict[str, Any], repo_root: str | Path = ".") -> None:
        self.log_path = Path(log_path)
        self.config = config
        self.config_hash = compute_config_hash(config)
        self.repo_root = Path(repo_root)

    def make_run_record(
        self,
        *,
        run_id: str,
        system_id: str,
        query_id: str,
        query_text: str,
        repeat_idx: int = 0,
        generator_model: str,
        decoding_params: dict[str, Any],
        status: Literal["approved", "failed_audit", "insufficient_evidence", "error"],
        retrieval_bundle: RetrievalBundle | None = None,
        attempts: list[AttemptRecord] | None = None,
        final_report: PerspectiveReport | None = None,
        total_latency_s: float = 0.0,
        total_prompt_tokens: int = 0,
        total_completion_tokens: int = 0,
        is_fixture: bool = False,
        error_message: str | None = None,
    ) -> RunRecord:
        """Construct a RunRecord auto-populated with timestamp, git rev, and config hash."""
        project_cfg = self.config.get("project", {})
        return RunRecord(
            run_id=run_id,
            system_id=system_id,
            query_id=query_id,
            query_text=query_text,
            repeat_idx=repeat_idx,
            timestamp_utc=datetime.now(timezone.utc).isoformat(),
            git_commit=get_git_revision(self.repo_root),
            config_hash=self.config_hash,
            corpus_version=str(project_cfg.get("corpus_version", "unfrozen")),
            index_version=str(project_cfg.get("index_version", "unfrozen")),
            generator_model=generator_model,
            decoding_params=decoding_params,
            retrieval_bundle=retrieval_bundle,
            attempts=attempts or [],
            final_report=final_report,
            status=status,
            total_latency_s=total_latency_s,
            total_prompt_tokens=total_prompt_tokens,
            total_completion_tokens=total_completion_tokens,
            is_fixture=is_fixture,
            error_message=error_message,
        )

    def append(self, record: RunRecord) -> None:
        """Persist one validated RunRecord as a single JSON line."""
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(record.model_dump_json() + "\n")

    def load_all(self) -> list[RunRecord]:
        """Load all RunRecords from disk in append order."""
        if not self.log_path.exists():
            return []
        records: list[RunRecord] = []
        with self.log_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                stripped = line.strip()
                if stripped:
                    records.append(RunRecord.model_validate_json(stripped))
        return records

    def completed_keys(self) -> set[tuple[str, str, int]]:
        """Return (system_id, query_id, repeat_idx) keys already logged for resume-on-crash."""
        return {(r.system_id, r.query_id, r.repeat_idx) for r in self.load_all()}
