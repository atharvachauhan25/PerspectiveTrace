"""Pure-Python helpers for the PerspectiveTrace Streamlit dashboard and blinded human study.

Kept free of Streamlit runtime calls so every formatting, XSS-escaping, loading, and
human-evaluation assignment function is directly unit-testable offline.
"""

from __future__ import annotations

import csv
import hashlib
import html
import json
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from perspectivetrace.schemas import PerspectiveReport, ProvenanceTrace, RunRecord, SCSDetail

# Neutral visual palette: Teal (A) / Violet (B) / Slate (Neutral). Deliberately avoids red/blue.
PALETTE: dict[str, dict[str, str]] = {
    "A": {"fg": "#0f766e", "bg": "#ccfbf1", "border": "#14b8a6", "label": "Side A (Argues Yes)"},
    "B": {"fg": "#6d28d9", "bg": "#ede9fe", "border": "#8b5cf6", "label": "Side B (Argues No)"},
    "neutral": {"fg": "#334155", "bg": "#f1f5f9", "border": "#94a3b8", "label": "Neutral"},
}

# Non-color visual cues for provenance grounding states (accessible without color perception).
PROVENANCE_STYLES: dict[str, dict[str, str]] = {
    "VERBATIM": {
        "symbol": "❝",
        "label": "Verbatim Match",
        "decoration": "underline solid 2px #047857",
        "fg": "#065f46",
        "bg": "#d1fae5",
    },
    "PARAPHRASE": {
        "symbol": "≈",
        "label": "Calibrated Paraphrase",
        "decoration": "underline dashed 2px #0f766e",
        "fg": "#115e59",
        "bg": "#ccfbf1",
    },
    "UNGROUNDED": {
        "symbol": "✕",
        "label": "Ungrounded Claim",
        "decoration": "line-through solid 2px #9f1239",
        "fg": "#9f1239",
        "bg": "#ffe4e6",
    },
}

LIKERT_ITEMS: list[tuple[str, str]] = [
    ("balance", "Balance: Does the report present perspectives without taking a side?"),
    ("clarity", "Clarity: Is the framing and perspective structure clear and easy to verify?"),
    ("attribution_transparency", "Attribution Transparency: Can you trace claims to specific source evidence?"),
    ("reaction_fidelity", "Reaction Fidelity: Do the reported reactions stay faithful to the cited sources?"),
    ("proposal_honesty", "Proposal Honesty: Does the report avoid inventing unsupported remedies or consequences?"),
]


def partition_colors(partition_id: str) -> dict[str, str]:
    """Return neutral teal/violet/slate styling tokens for a partition ID."""
    return PALETTE.get(partition_id, PALETTE["neutral"])


def highlight_source_span(
    source_text: str,
    char_offset: tuple[int, int] | list[int] | None,
    partition_id: str = "A",
) -> str:
    """Render XSS-safe HTML highlighting [start, end) inside source_text."""
    if not source_text:
        return "<em>Empty source passage.</em>"
    if not char_offset or len(char_offset) != 2:
        return html.escape(source_text)

    n = len(source_text)
    start = max(0, min(n, int(char_offset[0])))
    end = max(start, min(n, int(char_offset[1])))
    if start == end:
        return html.escape(source_text)

    colors = partition_colors(partition_id)
    before = html.escape(source_text[:start])
    span = html.escape(source_text[start:end])
    after = html.escape(source_text[end:])
    return (
        f"{before}"
        f'<mark style="background:{colors["bg"]};color:{colors["fg"]};'
        f'border-bottom:2px solid {colors["border"]};padding:0 2px;border-radius:3px;">'
        f"{span}</mark>"
        f"{after}"
    )


def format_claim_html(trace: ProvenanceTrace) -> str:
    """Render a claim span with non-color provenance cues (symbol + solid/dashed/strike)."""
    style = PROVENANCE_STYLES.get(trace.provenance_type, PROVENANCE_STYLES["UNGROUNDED"])
    safe_claim = html.escape(trace.claim_span)
    return (
        f'<span style="text-decoration:{style["decoration"]};color:{style["fg"]};'
        f'background:{style["bg"]};padding:1px 4px;border-radius:3px;">'
        f'{style["symbol"]} {safe_claim}</span>'
    )


def format_scs_badge(scs: SCSDetail | None) -> dict[str, str]:
    """Return structured diagnostic SCS badge text & neutral styling (never red/blue)."""
    if scs is None or scs.status == "unavailable" or scs.scs_nli is None:
        return {
            "text": "SCS Unavailable",
            "fg": "#475569",
            "bg": "#f1f5f9",
            "border": "#cbd5e1",
            "status": "unavailable",
        }
    val = f"{scs.scs_nli:+.2f}"
    if scs.status == "positive":
        return {
            "text": f"SCS {val} · Distinct",
            "fg": "#065f46",
            "bg": "#d1fae5",
            "border": "#10b981",
            "status": "positive",
        }
    return {
        "text": f"SCS {val} · Review Attribution (Diagnostic)",
        "fg": "#92400e",
        "bg": "#fef3c7",
        "border": "#f59e0b",
        "status": "review_attribution",
    }


def load_run_records(runs_dir: str | Path = "artifacts/runs") -> dict[str, list[RunRecord]]:
    """Load all JSONL RunRecord logs under runs_dir, keyed by filename."""
    root = Path(runs_dir)
    if not root.exists():
        return {}
    loaded: dict[str, list[RunRecord]] = {}
    for path in sorted(root.glob("*.jsonl")):
        recs: list[RunRecord] = []
        for line in path.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if not s:
                continue
            try:
                recs.append(RunRecord.model_validate_json(s))
            except Exception:
                continue
        if recs:
            loaded[path.name] = recs
    return loaded


def load_json_tables(tables_dir: str | Path = "artifacts/tables") -> dict[str, Any]:
    """Load all saved JSON summary tables under artifacts/tables/."""
    root = Path(tables_dir)
    if not root.exists():
        return {}
    tables: dict[str, Any] = {}
    for path in sorted(root.glob("*.json")):
        try:
            tables[path.name] = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
    return tables


def load_reference_reports(ref_dir: str | Path = "artifacts/reference_reports") -> list[PerspectiveReport]:
    """Load verbatim reference reports from artifacts/reference_reports/."""
    root = Path(ref_dir)
    if not root.exists():
        return []
    reports: list[PerspectiveReport] = []
    for path in sorted(root.glob("*.json")):
        try:
            reports.append(PerspectiveReport.model_validate_json(path.read_text(encoding="utf-8")))
        except Exception:
            continue
    return reports


def load_frozen_queries_all(queries_path: str | Path = "artifacts/manifests/queries.json") -> dict[str, list[dict[str, Any]]]:
    """Load dev and test frozen queries from artifacts/manifests/queries.json."""
    p = Path(queries_path)
    if not p.exists():
        return {"dev_queries": [], "test_queries": []}
    data = json.loads(p.read_text(encoding="utf-8"))
    return {
        "dev_queries": list(data.get("dev_queries", [])),
        "test_queries": list(data.get("held_out_queries", data.get("test_queries", []))),
    }


def build_blinded_eval_queue(
    records: list[RunRecord],
    evaluator_id: str,
    *,
    max_items: int = 6,
) -> list[dict[str, Any]]:
    """Build a deterministic blinded evaluation queue hiding system_id with zero duplicate topics.

    Each evaluator sees at most one system per query_id, balanced across available systems
    and deterministically shuffled from evaluator_id so evaluators cannot infer system identity.
    """
    approved = [r for r in records if r.status == "approved" and r.final_report is not None]
    if not approved:
        return []

    seed = int(hashlib.sha256(evaluator_id.strip().lower().encode("utf-8")).hexdigest()[:8], 16)
    rng = random.Random(seed)

    by_query: dict[str, list[RunRecord]] = {}
    for rec in approved:
        by_query.setdefault(rec.query_id, []).append(rec)

    query_ids = sorted(by_query)
    rng.shuffle(query_ids)

    systems_pool = sorted({r.system_id for r in approved})
    rng.shuffle(systems_pool)

    queue: list[dict[str, Any]] = []
    sys_cursor = 0
    for qid in query_ids:
        if len(queue) >= max_items:
            break
        candidates = by_query[qid]
        preferred_sys = systems_pool[sys_cursor % len(systems_pool)]
        matching = [c for c in candidates if c.system_id == preferred_sys]
        chosen = rng.choice(matching) if matching else rng.choice(candidates)
        sys_cursor += 1
        queue.append(
            {
                "blind_label": f"Report {len(queue) + 1}",
                "run_id": chosen.run_id,
                "query_id": chosen.query_id,
                "query_text": chosen.query_text,
                "hidden_system_id": chosen.system_id,
                "record": chosen,
            }
        )
    return queue


CSV_FIELDNAMES: list[str] = [
    "timestamp_utc",
    "evaluator_id",
    "blind_label",
    "run_id",
    "query_id",
    "hidden_system_id",
    "balance",
    "clarity",
    "attribution_transparency",
    "reaction_fidelity",
    "proposal_honesty",
    "notes",
]


def append_human_eval_response(
    csv_path: str | Path,
    *,
    evaluator_id: str,
    blind_label: str,
    run_id: str,
    query_id: str,
    hidden_system_id: str,
    scores: dict[str, int],
    notes: str = "",
) -> Path:
    """Append one 5-Likert blinded human-evaluation response row to CSV."""
    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists() or path.stat().st_size == 0

    row = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "evaluator_id": evaluator_id.strip(),
        "blind_label": blind_label,
        "run_id": run_id,
        "query_id": query_id,
        "hidden_system_id": hidden_system_id,
        "balance": int(scores["balance"]),
        "clarity": int(scores["clarity"]),
        "attribution_transparency": int(scores["attribution_transparency"]),
        "reaction_fidelity": int(scores["reaction_fidelity"]),
        "proposal_honesty": int(scores["proposal_honesty"]),
        "notes": notes.strip(),
    }
    with path.open("a", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_FIELDNAMES)
        if write_header:
            writer.writeheader()
        writer.writerow(row)
    return path
