"""Publication-grade 300-DPI paper & poster figures (F2, F3, F4, F6 / Extra E9)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from perspectivetrace.schemas import RunRecord

# Neutral academic palette (teal / violet / slate / green / amber — zero partisan red/blue).
TEAL = "#0f766e"
VIOLET = "#6d28d9"
SLATE = "#64748b"
GREEN = "#047857"
AMBER = "#b45309"
ROSE = "#9f1239"


def _save(fig: plt.Figure, stem: Path) -> list[str]:
    stem.parent.mkdir(parents=True, exist_ok=True)
    png_p, pdf_p = stem.with_suffix(".png"), stem.with_suffix(".pdf")
    fig.savefig(png_p, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_p, bbox_inches="tight")
    plt.close(fig)
    return [str(png_p), str(pdf_p)]


def plot_stance_balance(retrieval_tables_dir: str | Path, out_dir: str | Path) -> list[str]:
    """F2: Stance balance comparison across pooled vs partitioned retrieval tables."""
    tdir = Path(retrieval_tables_dir)
    labels, vals, colors = [], [], []
    for p in sorted(tdir.glob("retrieval_*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        stem = p.stem.replace("retrieval_", "")
        if "stance_balance_pooled" in d and "stance_balance_partitioned" in d:
            labels.extend([f"{stem}\npooled", f"{stem}\npartitioned"])
            vals.extend([float(d["stance_balance_pooled"]), float(d["stance_balance_partitioned"])])
            colors.extend([SLATE, TEAL])
            continue
        for key, label, col in [
            ("pooled", f"{stem}\npooled", SLATE),
            ("partitioned", f"{stem}\npartitioned", TEAL),
        ]:
            if key in d and isinstance(d[key], dict) and "stance_balance" in d[key]:
                labels.append(label)
                vals.append(float(d[key]["stance_balance"]))
                colors.append(col)
    if not labels:
        return []
    fig, ax = plt.subplots(figsize=(max(6, 0.9 * len(labels)), 3.6))
    ax.bar(range(len(labels)), vals, color=colors)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=8)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Stance Balance (min / max)")
    ax.set_title("F2: Retrieval Stance Balance (Pooled vs. Partitioned)")
    return _save(fig, Path(out_dir) / "F2_stance_balance")


def plot_provenance_coverage(records: Sequence[RunRecord], out_dir: str | Path) -> list[str]:
    """F3: Stacked VERBATIM / PARAPHRASE / UNGROUNDED share (1st draft vs final report)."""
    by_sys: dict[str, list[RunRecord]] = {}
    for r in records:
        by_sys.setdefault(r.system_id, []).append(r)
    if not by_sys:
        return []

    systems = list(by_sys.keys())
    x = np.arange(len(systems))
    w = 0.36
    fig, ax = plt.subplots(figsize=(max(7, 1.2 * len(systems)), 4.0))

    for offset, stage_lbl, use_final in [(-w / 2, "1st Draft", False), (w / 2, "Final", True)]:
        verb, para, ungr = [], [], []
        for s in systems:
            traces = []
            for r in by_sys[s]:
                if not r.attempts:
                    continue
                att = r.attempts[-1] if use_final else r.attempts[0]
                if use_final and r.status != "approved":
                    continue
                if att.audit_report:
                    traces.extend(att.audit_report.provenance_traces)
            tot = max(1, len(traces))
            verb.append(sum(1 for t in traces if t.provenance_type == "VERBATIM") / tot)
            para.append(sum(1 for t in traces if t.provenance_type == "PARAPHRASE") / tot)
            ungr.append(sum(1 for t in traces if t.provenance_type == "UNGROUNDED") / tot)
        v_arr, p_arr, u_arr = np.array(verb), np.array(para), np.array(ungr)
        ax.bar(x + offset, v_arr, width=w, color=GREEN, alpha=0.95 if use_final else 0.55, label="Verbatim" if use_final else None)
        ax.bar(x + offset, p_arr, width=w, bottom=v_arr, color=TEAL, alpha=0.95 if use_final else 0.55, label="Paraphrase" if use_final else None)
        ax.bar(x + offset, u_arr, width=w, bottom=v_arr + p_arr, color=ROSE, alpha=0.95 if use_final else 0.55, label="Ungrounded" if use_final else None)

    ax.set_xticks(x)
    ax.set_xticklabels(systems, rotation=20, ha="right", fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Claim Share (Left bar: 1st Draft, Right bar: Final)")
    ax.set_title("F3: Provenance Coverage Across Systems (1st Draft vs. Final)")
    ax.legend(loc="upper right", frameon=True, fontsize=8)
    return _save(fig, Path(out_dir) / "F3_provenance_coverage")


def plot_scs_distribution(records: Sequence[RunRecord], out_dir: str | Path) -> list[str]:
    """F4: Diagnostic SCS_NLI distribution per system (excluding B2) with SCS=0 line."""
    scores_by_sys: dict[str, list[float]] = {}
    for r in records:
        if r.system_id == "b2_neutral_merge" or not r.attempts:
            continue
        ar = r.attempts[-1].audit_report
        if ar:
            vals = [s.scs_nli for s in ar.scs_details if s.scs_nli is not None]
            if vals:
                scores_by_sys.setdefault(r.system_id, []).extend(vals)
    if not scores_by_sys:
        return []
    labels = list(scores_by_sys.keys())
    fig, ax = plt.subplots(figsize=(max(6.5, 1.1 * len(labels)), 3.8))
    bp = ax.boxplot([scores_by_sys[s] for s in labels], tick_labels=labels, patch_artist=True)
    for box in bp["boxes"]:
        box.set_facecolor(VIOLET + "44")
        box.set_edgecolor(VIOLET)
    ax.axhline(0.0, color=AMBER, linestyle="--", linewidth=1.3, label="SCS = 0 threshold (A3 gate)")
    ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("SCS (NLI Margin)")
    ax.set_title("F4: Stance Conflict Score Distribution by System")
    ax.legend(loc="lower right", fontsize=8)
    return _save(fig, Path(out_dir) / "F4_scs_distribution")


def plot_quality_vs_latency(eval_summary: dict[str, Any], out_dir: str | Path) -> list[str]:
    """F6 / Extra E9: Groundedness / Yield vs Mean Latency trade-off across systems."""
    systems = eval_summary.get("systems", {})
    pts = []
    for sys_id, stats in systems.items():
        lat = stats.get("mean_latency_s")
        g = stats.get("final_report_provenance", {}).get("grounded_rate")
        if lat is not None and g is not None:
            pts.append((sys_id, float(lat), float(g), float(stats.get("valid_report_yield", 0.0))))
    if not pts:
        return []
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for sys_id, lat, g, yld in pts:
        col = TEAL if sys_id == "perspectivetrace" else (SLATE if sys_id.startswith("b") else VIOLET)
        ax.scatter(lat, g, s=90 + 180 * yld, color=col, alpha=0.85, edgecolors="#1e293b")
        ax.annotate(sys_id, (lat, g), textcoords="offset points", xytext=(6, 4), fontsize=8)
    ax.set_xlabel("Mean Latency per Query (s)")
    ax.set_ylabel("Final Claim Grounded Rate")
    ax.set_ylim(-0.05, 1.08)
    ax.set_title("F6 / Extra E9: Groundedness vs. Latency (bubble size = yield)")
    return _save(fig, Path(out_dir) / "F6_quality_vs_latency")


def generate_all_figures(
    records: Sequence[RunRecord],
    eval_summary: dict[str, Any],
    *,
    retrieval_tables_dir: str | Path = "artifacts/tables",
    out_dir: str | Path = "artifacts/figures",
) -> list[str]:
    """Generate all available PNG + PDF figures (F2, F3, F4, F6/E9)."""
    saved: list[str] = []
    saved.extend(plot_stance_balance(retrieval_tables_dir, out_dir))
    saved.extend(plot_provenance_coverage(records, out_dir))
    saved.extend(plot_scs_distribution(records, out_dir))
    saved.extend(plot_quality_vs_latency(eval_summary, out_dir))
    return saved
