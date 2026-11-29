"""Bootstrap CIs, paired tests, human-study stats, HILT taxonomy, and paper tables (T3-T5)."""

from __future__ import annotations

import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from perspectivetrace.benchmark import ALL_SYSTEMS, summarize_runs
from perspectivetrace.run_logger import RunLogger
from perspectivetrace.schemas import PerspectiveReport, RunRecord
from perspectivetrace.ui.helpers import LIKERT_ITEMS

_WORD_RE = re.compile(r"\w+")
_ACRONYM_RE = re.compile(r"\b[A-Z]{2,6}\b")
_YEAR_DATE_RE = re.compile(r"\b(?:19|20)\d{2}\b|\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\b", re.I)
_NUM_RE = re.compile(r"\b\d[\d,.%]*\b")
_GEO_WORDS = {"us", "u.s", "uk", "china", "russia", "europe", "india", "california", "texas", "york", "washington"}
_SPEECH_VERBS = ("said", "argued", "claimed", "stated", "warned", "called", "urged", "proposed")


def bootstrap_ci(
    values: Sequence[float],
    *,
    n_resamples: int = 1000,
    seed: int = 2026,
) -> dict[str, Any]:
    """Compute percentile 95% bootstrap confidence interval for the mean."""
    arr = np.asarray(list(values), dtype=float)
    if arr.size == 0:
        return {"n": 0, "mean": None, "ci_low": None, "ci_high": None}
    mean = float(np.mean(arr))
    if arr.size == 1:
        val = round(mean, 4)
        return {"n": 1, "mean": val, "ci_low": val, "ci_high": val}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_resamples, arr.size))
    boot_means = np.mean(arr[idx], axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return {
        "n": int(arr.size),
        "mean": round(mean, 4),
        "ci_low": round(float(lo), 4),
        "ci_high": round(float(hi), 4),
    }


def paired_bootstrap_delta(
    sys_a_by_q: dict[str, float],
    sys_b_by_q: dict[str, float],
    *,
    n_resamples: int = 1000,
    seed: int = 2026,
) -> dict[str, Any]:
    """Compute two-sided paired bootstrap 95% CI and p-value for (A - B) on shared query IDs."""
    shared = sorted(set(sys_a_by_q) & set(sys_b_by_q))
    if not shared:
        return {"n_paired": 0, "mean_delta": None, "ci_low": None, "ci_high": None, "p_value": None}
    diffs = np.asarray([sys_a_by_q[q] - sys_b_by_q[q] for q in shared], dtype=float)
    mean_d = float(np.mean(diffs))
    if diffs.size == 1:
        val = round(mean_d, 4)
        return {"n_paired": 1, "mean_delta": val, "ci_low": val, "ci_high": val, "p_value": 1.0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, diffs.size, size=(n_resamples, diffs.size))
    boot = np.mean(diffs[idx], axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    centered = boot - np.mean(boot)
    p_val = float(np.mean(np.abs(centered) >= abs(mean_d)))
    return {
        "n_paired": int(diffs.size),
        "mean_delta": round(mean_d, 4),
        "ci_low": round(float(lo), 4),
        "ci_high": round(float(hi), 4),
        "p_value": round(p_val, 4),
    }


def compute_krippendorff_alpha(units_by_rater: dict[str, dict[str, float]]) -> float | None:
    """Compute interval Krippendorff's alpha from {rater_id: {unit_id: value}} with missing data."""
    units: dict[str, list[float]] = defaultdict(list)
    for rater_map in units_by_rater.values():
        for unit_id, val in rater_map.items():
            if val is not None:
                units[unit_id].append(float(val))

    pairable = [vals for vals in units.values() if len(vals) >= 2]
    if not pairable:
        return None

    all_vals: list[float] = []
    obs_num = 0.0
    total_n = 0
    for vals in pairable:
        m = len(vals)
        total_n += m
        all_vals.extend(vals)
        pair_sq = sum((vals[i] - vals[j]) ** 2 for i in range(m) for j in range(m) if i != j)
        obs_num += pair_sq / (m - 1)

    d_o = obs_num / total_n
    arr = np.asarray(all_vals, dtype=float)
    if arr.size < 2:
        return None
    d_e = float(2.0 * np.sum((arr - np.mean(arr)) ** 2) / (arr.size - 1))
    if d_e == 0.0:
        return 1.0 if d_o == 0.0 else 0.0
    return round(float(1.0 - (d_o / d_e)), 4)


def analyze_human_eval(csv_path: str | Path) -> dict[str, Any]:
    """Summarize blinded 5-Likert responses (per-system means + Krippendorff's alpha)."""
    path = Path(csv_path)
    if not path.exists():
        return {"exists": False, "n_ratings": 0, "n_evaluators": 0}

    rows = list(csv.DictReader(path.open("r", encoding="utf-8")))
    dims = [k for k, _ in LIKERT_ITEMS]
    evaluators = sorted({r["evaluator_id"] for r in rows if r.get("evaluator_id")})
    by_sys: dict[str, list[dict[str, str]]] = defaultdict(list)
    units_by_dim_rater: dict[str, dict[str, dict[str, float]]] = {
        d: defaultdict(dict) for d in dims
    }

    for r in rows:
        sys_id = r.get("hidden_system_id", "unknown")
        by_sys[sys_id].append(r)
        ev = r.get("evaluator_id", "")
        unit_key = r.get("run_id") or f"{sys_id}:{r.get('query_id', '')}"
        for d in dims:
            raw_v = r.get(d, "")
            if raw_v != "":
                units_by_dim_rater[d][ev][unit_key] = float(raw_v)

    sys_scores: dict[str, Any] = {}
    for sys_id, srows in sorted(by_sys.items()):
        sys_scores[sys_id] = {
            "n_ratings": len(srows),
            **{
                d: bootstrap_ci([float(r[d]) for r in srows if r.get(d, "") != ""])
                for d in dims
            },
        }

    alphas = {d: compute_krippendorff_alpha(units_by_dim_rater[d]) for d in dims}
    return {
        "exists": True,
        "csv_path": str(path),
        "n_ratings": len(rows),
        "n_evaluators": len(evaluators),
        "krippendorff_alpha": alphas,
        "by_system": sys_scores,
    }


def compute_front_and_proposal_metrics(
    records: list[RunRecord],
    *,
    reference_reports: list[PerspectiveReport] | None = None,
) -> dict[str, Any]:
    """Compute front coverage, proposal presence/correct absence, and 1st vs final SCS accuracy."""
    ref_no_proposal_by_topic: dict[str, set[str]] = {}
    if reference_reports:
        for ref in reference_reports:
            empty_parts = {
                f.partition_id
                for f in ref.fronts
                if f.proposal_status == "no_proposal_found_in_retrieved_evidence"
            }
            ref_no_proposal_by_topic[ref.query_topic.strip().lower()] = empty_parts

    by_sys: dict[str, list[RunRecord]] = defaultdict(list)
    for r in records:
        by_sys[r.system_id].append(r)

    out: dict[str, Any] = {}
    for sys_id, recs in by_sys.items():
        if sys_id == "b2_neutral_merge":
            out[sys_id] = {
                "front_coverage": "N/A",
                "proposal_reporting": "N/A",
                "scs_accuracy_first_draft": "N/A",
                "scs_accuracy_final": "N/A",
            }
            continue

        front_covs: list[float] = []
        total_fronts = 0
        fronts_with_proposals = 0
        fronts_no_proposal = 0
        ref_abs_hits = 0
        ref_abs_total = 0

        scs1_pos = 0
        scs1_tot = 0
        scs_fin_pos = 0
        scs_fin_tot = 0

        for rec in recs:
            expected_parts = (
                list(rec.retrieval_bundle.hits_by_partition.keys())
                if rec.retrieval_bundle and rec.retrieval_bundle.hits_by_partition
                else ["A", "B"]
            )
            if rec.status == "approved" and rec.final_report is not None:
                got_parts = {f.partition_id for f in rec.final_report.fronts if f.reactions or f.proposals}
                cov = len(got_parts & set(expected_parts)) / max(1, len(expected_parts))
                front_covs.append(cov)
                ref_empty = ref_no_proposal_by_topic.get(rec.query_text.strip().lower(), set())
                for f in rec.final_report.fronts:
                    total_fronts += 1
                    if f.proposals:
                        fronts_with_proposals += 1
                    else:
                        fronts_no_proposal += 1
                    if f.partition_id in ref_empty:
                        ref_abs_total += 1
                        if f.proposal_status == "no_proposal_found_in_retrieved_evidence":
                            ref_abs_hits += 1
            else:
                front_covs.append(0.0)

            if rec.attempts and rec.attempts[0].audit_report:
                for scs in rec.attempts[0].audit_report.scs_details:
                    if scs.scs_nli is not None:
                        scs1_tot += 1
                        if scs.scs_nli > 0:
                            scs1_pos += 1
            if rec.status == "approved" and rec.attempts and rec.attempts[-1].audit_report:
                for scs in rec.attempts[-1].audit_report.scs_details:
                    if scs.scs_nli is not None:
                        scs_fin_tot += 1
                        if scs.scs_nli > 0:
                            scs_fin_pos += 1

        out[sys_id] = {
            "front_coverage": bootstrap_ci(front_covs),
            "proposal_reporting": {
                "total_fronts": total_fronts,
                "fronts_with_proposals": fronts_with_proposals,
                "fronts_no_proposal_reported": fronts_no_proposal,
                "no_proposal_rate": round(fronts_no_proposal / total_fronts, 4) if total_fronts else None,
                "reference_correct_absence_rate": (
                    round(ref_abs_hits / ref_abs_total, 4) if ref_abs_total else None
                ),
                "reference_absence_denominator": ref_abs_total,
            },
            "scs_accuracy_first_draft": {
                "n_positions": scs1_tot,
                "rate": round(scs1_pos / scs1_tot, 4) if scs1_tot else None,
            },
            "scs_accuracy_final": {
                "n_positions": scs_fin_tot,
                "rate": round(scs_fin_pos / scs_fin_tot, 4) if scs_fin_tot else None,
            },
        }
    return out


def _suggest_hilt_category(claim: str, flags: Sequence[str]) -> str:
    """Draft HILT hallucination category (marked for human verification in Table T5)."""
    low = claim.lower()
    if "numeric_mismatch" in flags or _NUM_RE.search(claim):
        if _YEAR_DATE_RE.search(claim):
            return "time_wrap"
        return "numeric_nuisance"
    if _ACRONYM_RE.search(claim):
        return "acronym_ambiguity"
    if any(g in low for g in _GEO_WORDS):
        return "geographic_erratum"
    if any(v in low for v in _SPEECH_VERBS):
        return "virtual_voice"
    if "entity_mismatch" in flags:
        return "generated_golem"
    return "other_ungrounded"


def export_hilt_error_table(
    records: list[RunRecord],
    *,
    out_csv: str | Path,
    out_json: str | Path,
) -> dict[str, Any]:
    """Export ungrounded/rejected claims with draft HILT categories for error table T5 (Extra E3)."""
    rows: list[dict[str, Any]] = []
    counts_by_sys: dict[str, Counter[str]] = defaultdict(Counter)
    overall_counts: Counter[str] = Counter()

    for rec in records:
        for att in rec.attempts:
            if not att.audit_report:
                continue
            for tr in att.audit_report.provenance_traces:
                if tr.provenance_type != "UNGROUNDED":
                    continue
                cat = _suggest_hilt_category(tr.claim_span, tr.factoid_flags)
                counts_by_sys[rec.system_id][cat] += 1
                overall_counts[cat] += 1
                rows.append(
                    {
                        "run_id": rec.run_id,
                        "system_id": rec.system_id,
                        "query_id": rec.query_id,
                        "attempt": att.attempt_number,
                        "run_status": rec.status,
                        "claim_span": tr.claim_span,
                        "factoid_flags": ",".join(tr.factoid_flags),
                        "draft_hilt_category": cat,
                        "needs_human_review": True,
                        "human_hilt_category": "",
                    }
                )

    csv_p = Path(out_csv)
    csv_p.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "run_id",
        "system_id",
        "query_id",
        "attempt",
        "run_status",
        "claim_span",
        "factoid_flags",
        "draft_hilt_category",
        "needs_human_review",
        "human_hilt_category",
    ]
    with csv_p.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    summary = {
        "total_ungrounded_claims": len(rows),
        "overall_hilt_counts": dict(overall_counts),
        "by_system": {k: dict(v) for k, v in counts_by_sys.items()},
        "csv_path": str(csv_p),
        "note": "draft_hilt_category is heuristic and flagged needs_human_review=True before paper freeze.",
    }
    json_p = Path(out_json)
    json_p.parent.mkdir(parents=True, exist_ok=True)
    json_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def compare_generators(logs_by_label: dict[str, str | Path], *, nli_scorer: Any | None = None) -> dict[str, Any]:
    """Compare systems across multiple generator JSONL files on shared queries (Extra E6)."""
    loaded: dict[str, list[RunRecord]] = {}
    qids_per_log: list[set[str]] = []
    for label, path in logs_by_label.items():
        p = Path(path)
        recs = [RunRecord.model_validate_json(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
        loaded[label] = recs
        qids_per_log.append({r.query_id for r in recs if r.status != "error"})

    shared_qids = sorted(set.intersection(*qids_per_log)) if qids_per_log else []
    summaries: dict[str, Any] = {}
    for label, recs in loaded.items():
        matched = [r for r in recs if r.query_id in shared_qids] if shared_qids else recs
        summaries[label] = summarize_runs(matched, nli_scorer=nli_scorer)

    return {
        "shared_non_error_queries": shared_qids,
        "n_shared_queries": len(shared_qids),
        "generators": summaries,
    }


def _per_query_vectors(records: list[RunRecord]) -> dict[str, dict[str, dict[str, float]]]:
    """Collect per-(system, query_id) means for yield, grounded rate, scs_nli, and latency."""
    acc: dict[str, dict[str, dict[str, list[float]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )
    for rec in records:
        qid = rec.query_id
        d = acc[rec.system_id][qid]
        d["yield"].append(1.0 if rec.status == "approved" else 0.0)
        d["latency_s"].append(rec.total_latency_s)
        if rec.status == "approved" and rec.attempts and rec.attempts[-1].audit_report:
            traces = rec.attempts[-1].audit_report.provenance_traces
            if traces:
                g = sum(1 for t in traces if t.provenance_type in {"VERBATIM", "PARAPHRASE"}) / len(traces)
                d["grounded_rate"].append(g)
            if rec.system_id != "b2_neutral_merge":
                scs_vals = [s.scs_nli for s in rec.attempts[-1].audit_report.scs_details if s.scs_nli is not None]
                if scs_vals:
                    d["scs_nli"].append(float(np.mean(scs_vals)))

    out: dict[str, dict[str, dict[str, float]]] = {}
    for sys_id, qmap in acc.items():
        out[sys_id] = {}
        for metric in ("yield", "grounded_rate", "scs_nli", "latency_s"):
            out[sys_id][metric] = {
                qid: float(np.mean(vals))
                for qid, mdict in qmap.items()
                for vals in [mdict.get(metric, [])]
                if vals
            }
    return out


def _render_markdown_table(summary: dict[str, Any], boot: dict[str, Any]) -> str:
    lines = [
        "| System | Runs | Approved | Yield (95% CI) | Final Grounded (95% CI) | Mean SCS NLI (95% CI) | Stance Div | Latency (s) |",
        "|---|---:|---:|---|---|---|---|---|",
    ]
    for sys_id, stats in summary["systems"].items():
        d = stats["denominators"]
        b = boot.get(sys_id, {})

        def _fmt_ci(key: str) -> str:
            entry = b.get(key)
            if not entry or entry.get("mean") is None:
                return "—"
            return f"{entry['mean']:.3f} [{entry['ci_low']:.3f}, {entry['ci_high']:.3f}]"

        scs_str = "N/A" if stats["scs"] == "N/A" else _fmt_ci("scs_nli")
        div = stats["stance_divergence"]
        div_str = "N/A" if div == "N/A" else (f"{div['mean_stance_divergence']:.3f}" if div.get("mean_stance_divergence") is not None else "—")
        lines.append(
            f"| `{sys_id}` | {d['n_runs']} | {d['n_approved_reports']} | "
            f"{_fmt_ci('yield')} | {_fmt_ci('grounded_rate')} | {scs_str} | {div_str} | "
            f"{stats['mean_latency_s'] if stats['mean_latency_s'] is not None else '—'} |"
        )
    return "\n".join(lines) + "\n"


def _render_latex_table(summary: dict[str, Any], boot: dict[str, Any]) -> str:
    rows = [
        r"\begin{tabular}{lrrllllr}",
        r"\toprule",
        r"System & $N$ & App. & Yield (95\% CI) & Grounded (95\% CI) & $\mathrm{SCS}_{\text{NLI}}$ & $\Delta_{\text{div}}$ & Lat (s) \\",
        r"\midrule",
    ]
    for sys_id, stats in summary["systems"].items():
        d = stats["denominators"]
        b = boot.get(sys_id, {})

        def _ci(k: str) -> str:
            e = b.get(k)
            if not e or e.get("mean") is None:
                return "--"
            return f"{e['mean']:.2f} ({e['ci_low']:.2f}--{e['ci_high']:.2f})"

        scs_s = "N/A" if stats["scs"] == "N/A" else _ci("scs_nli")
        div = stats["stance_divergence"]
        div_s = "N/A" if div == "N/A" else (f"{div['mean_stance_divergence']:.2f}" if div.get("mean_stance_divergence") is not None else "--")
        lat_s = f"{stats['mean_latency_s']:.1f}" if stats["mean_latency_s"] is not None else "--"
        esc = sys_id.replace("_", r"\_")
        rows.append(
            f"\\texttt{{{esc}}} & {d['n_runs']} & {d['n_approved_reports']} & {_ci('yield')} & {_ci('grounded_rate')} & {scs_s} & {div_s} & {lat_s} \\\\"
        )
    rows.extend([r"\bottomrule", r"\end{tabular}"])
    return "\n".join(rows) + "\n"


def evaluate_run_log(
    jsonl_path: str | Path,
    *,
    output_dir: str | Path = "artifacts/tables",
    prefix: str = "",
    nli_scorer: Any | None = None,
    reference_reports: list[PerspectiveReport] | None = None,
    human_csv: str | Path | None = None,
    compare_logs: dict[str, str | Path] | None = None,
    n_resamples: int = 1000,
) -> dict[str, Any]:
    """Run complete evaluation: summary, 1000-resample CIs, paired deltas, HILT, human eval, T3-T5."""
    log_p = Path(jsonl_path)
    records = [
        RunRecord.model_validate_json(line)
        for line in log_p.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    summary = summarize_runs(records, nli_scorer=nli_scorer)
    qvecs = _per_query_vectors(records)

    boot_cis: dict[str, Any] = {}
    for sys_id in summary["systems"]:
        if sys_id == "b2_neutral_merge":
            boot_cis[sys_id] = {
                "yield": bootstrap_ci(list(qvecs[sys_id]["yield"].values()), n_resamples=n_resamples),
                "grounded_rate": bootstrap_ci(list(qvecs[sys_id]["grounded_rate"].values()), n_resamples=n_resamples),
                "scs_nli": "N/A",
                "latency_s": bootstrap_ci(list(qvecs[sys_id]["latency_s"].values()), n_resamples=n_resamples),
            }
        else:
            boot_cis[sys_id] = {
                m: bootstrap_ci(list(qvecs[sys_id][m].values()), n_resamples=n_resamples)
                for m in ("yield", "grounded_rate", "scs_nli", "latency_s")
            }

    paired_vs_p: dict[str, Any] = {}
    if "perspectivetrace" in qvecs:
        for other in summary["systems"]:
            if other == "perspectivetrace":
                continue
            paired_vs_p[other] = {
                m: (
                    "N/A"
                    if (other == "b2_neutral_merge" and m == "scs_nli")
                    else paired_bootstrap_delta(
                        qvecs["perspectivetrace"][m], qvecs[other][m], n_resamples=n_resamples
                    )
                )
                for m in ("yield", "grounded_rate", "scs_nli")
            }

    front_prop = compute_front_and_proposal_metrics(records, reference_reports=reference_reports)
    out_d = Path(output_dir)
    out_d.mkdir(parents=True, exist_ok=True)
    hilt = export_hilt_error_table(
        records,
        out_csv=out_d / f"{prefix}hilt_errors.csv",
        out_json=out_d / f"{prefix}hilt_errors.json",
    )

    human_summary = analyze_human_eval(human_csv) if human_csv else None
    gen_cmp = compare_generators(compare_logs, nli_scorer=nli_scorer) if compare_logs else None

    full_report = {
        "source_log": str(log_p),
        "n_resamples": n_resamples,
        "summary": summary,
        "bootstrap_cis": boot_cis,
        "paired_deltas_vs_perspectivetrace": paired_vs_p,
        "front_and_proposal_metrics": front_prop,
        "hilt_summary": hilt,
        "human_eval": human_summary,
        "generator_comparison": gen_cmp,
    }

    (out_d / f"{prefix}eval_report.json").write_text(json.dumps(full_report, indent=2), encoding="utf-8")
    (out_d / f"{prefix}tables.md").write_text(_render_markdown_table(summary, boot_cis), encoding="utf-8")
    (out_d / f"{prefix}tables.tex").write_text(_render_latex_table(summary, boot_cis), encoding="utf-8")
    return full_report
