"""Cross-vendor LLM-as-judge scoring and human-rating correlation (Extra E7)."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Sequence

from scipy.stats import pearsonr, spearmanr

from perspectivetrace.llm import LLMClient, strip_think_tags
from perspectivetrace.schemas import RunRecord
from perspectivetrace.ui.helpers import LIKERT_ITEMS

JUDGE_SYSTEM_PROMPT = """You are an impartial journalism quality evaluator rating a perspective report on a 1-5 Likert scale.
Rate each dimension strictly from 1 (very poor) to 5 (excellent):
- balance: Does the report present perspectives without taking a side?
- clarity: Is the framing and structure clear and easy to verify?
- attribution_transparency: Can claims be traced to specific cited source evidence?
- reaction_fidelity: Do the reported reactions stay faithful to documented positions without exaggeration?
- proposal_honesty: Does the report avoid inventing unsupported remedies or consequences?

Output valid JSON only:
{
  "balance": 1-5,
  "clarity": 1-5,
  "attribution_transparency": 1-5,
  "reaction_fidelity": 1-5,
  "proposal_honesty": 1-5,
  "rationale": "<concise 1-2 sentence explanation>"
}"""


def _render_report_for_judge(rec: RunRecord) -> str:
    rep = rec.final_report
    assert rep is not None
    parts = [f"Query: {rep.query_topic}", f"Neutral framing: {rep.neutral_framing}"]
    if not rep.fronts:
        parts.append("Fronts: None (single merged summary)")
    for f in rep.fronts:
        items = [it.statement for it in [*f.reactions, *f.proposals]]
        parts.append(f"Partition {f.partition_id} ({f.stance_label}) [proposals={f.proposal_status}]: " + " | ".join(items))
    return "\n".join(parts)


def run_llm_judge(
    records: Sequence[RunRecord],
    *,
    config: dict[str, Any],
    llm: LLMClient,
    judge_profile: str = "gen-proxy-opus",
    output_jsonl: str | Path = "artifacts/runs/llm_judge.jsonl",
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Score approved reports with a cross-vendor judge LLM (crash-resumable)."""
    out_p = Path(output_jsonl)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    existing: list[dict[str, Any]] = []
    if out_p.exists():
        existing = [json.loads(l) for l in out_p.read_text(encoding="utf-8").splitlines() if l.strip()]
    done = {e["run_id"] for e in existing}

    dims = [k for k, _ in LIKERT_ITEMS]
    approved = [r for r in records if r.status == "approved" and r.final_report is not None]
    if limit is not None:
        approved = approved[:limit]

    for rec in approved:
        if rec.run_id in done:
            continue
        messages = [
            {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
            {"role": "user", "content": _render_report_for_judge(rec)},
        ]
        resp = llm.chat(messages, profile=judge_profile, json_mode=True)
        parsed = json.loads(strip_think_tags(resp.content))
        entry = {
            "run_id": rec.run_id,
            "system_id": rec.system_id,
            "query_id": rec.query_id,
            "judge_profile": judge_profile,
            "judge_model": resp.model,
            "scores": {d: int(parsed[d]) for d in dims},
            "rationale": str(parsed.get("rationale", "")),
        }
        with out_p.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\n")
        existing.append(entry)
        done.add(rec.run_id)
    return existing


def correlate_judge_with_humans(
    judge_records: Sequence[dict[str, Any]],
    human_csv: str | Path,
) -> dict[str, Any]:
    """Compute Pearson r and Spearman rho between LLM-as-judge and mean human ratings per run."""
    hpath = Path(human_csv)
    if not hpath.exists() or not judge_records:
        return {"n_matched_runs": 0, "correlations": {}}

    dims = [k for k, _ in LIKERT_ITEMS]
    hrows = list(csv.DictReader(hpath.open("r", encoding="utf-8")))
    human_means: dict[str, dict[str, list[float]]] = {}
    for row in hrows:
        rid = row.get("run_id", "")
        if not rid:
            continue
        bucket = human_means.setdefault(rid, {d: [] for d in dims})
        for d in dims:
            if row.get(d, "") != "":
                bucket[d].append(float(row[d]))

    j_by_run = {e["run_id"]: e["scores"] for e in judge_records}
    shared = sorted(set(human_means) & set(j_by_run))
    corrs: dict[str, Any] = {}
    for d in dims:
        xs = [float(j_by_run[rid][d]) for rid in shared if human_means[rid][d]]
        ys = [sum(human_means[rid][d]) / len(human_means[rid][d]) for rid in shared if human_means[rid][d]]
        if len(xs) >= 3 and len(set(xs)) > 1 and len(set(ys)) > 1:
            pr, pp = pearsonr(xs, ys)
            sr, sp = spearmanr(xs, ys)
            corrs[d] = {
                "n": len(xs),
                "pearson_r": round(float(pr), 4),
                "pearson_p": round(float(pp), 4),
                "spearman_rho": round(float(sr), 4),
                "spearman_p": round(float(sp), 4),
            }
        else:
            corrs[d] = {"n": len(xs), "pearson_r": None, "spearman_rho": None}
    return {"n_matched_runs": len(shared), "correlations": corrs}
