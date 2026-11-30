"""PerspectiveTrace Interactive Provenance Dashboard & Blinded Human-Eval UI.

Launch with:
    uv run streamlit run src/perspectivetrace/ui/app.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import altair as alt
import pandas as pd
import streamlit as st

from perspectivetrace.benchmark import ALL_SYSTEMS, build_paraphrase_verifier, run_single_system
from perspectivetrace.config import load_config
from perspectivetrace.run_logger import RunLogger
from perspectivetrace.schemas import DocumentedItem, Passage, PerspectiveReport, ProvenanceTrace, RunRecord
from perspectivetrace.ui.helpers import (
    LIKERT_ITEMS,
    PROVENANCE_STYLES,
    append_human_eval_response,
    build_blinded_eval_queue,
    format_claim_html,
    format_scs_badge,
    highlight_source_span,
    load_frozen_queries_all,
    load_json_tables,
    load_run_records,
    partition_colors,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = REPO_ROOT / "config.yaml"
DEFAULT_RUNS_DIR = REPO_ROOT / "artifacts" / "runs"
DEFAULT_TABLES_DIR = REPO_ROOT / "artifacts" / "tables"
DEFAULT_QUERIES = REPO_ROOT / "artifacts" / "manifests" / "queries.json"
DEFAULT_EVAL_CSV = REPO_ROOT / "artifacts" / "annotations" / "human_eval_responses.csv"


@st.cache_resource(show_spinner="Loading PerspectiveTrace retriever & verification models...")
def _load_live_stack(config_path: str, encoder: str, mock_nli: bool) -> dict[str, Any]:
    from perspectivetrace import corpus_cli
    from perspectivetrace.llm import LLMClient
    from perspectivetrace.provenance.nli import DeBERTaNLIScorer

    cfg = load_config(config_path)
    ret = corpus_cli.load_retriever(cfg, encoder, True, "multioped")
    llm = LLMClient(cfg)
    nli = DeBERTaNLIScorer(
        model_name=cfg.get("stance", {}).get("nli_model", "cross-encoder/nli-deberta-v3-large"),
        use_mock=mock_nli,
    )
    paraphrase_fn = build_paraphrase_verifier(
        cfg,
        encoder=ret.encoder,
        nli_scorer=nli,
        use_mock_aligner=mock_nli,
        aligner_device="cpu",
    )
    return {"cfg": cfg, "retriever": ret, "llm": llm, "nli": nli, "paraphrase_fn": paraphrase_fn}


def _passage_lookup(record: RunRecord) -> dict[str, Passage]:
    if not record.retrieval_bundle:
        return {}
    return {
        h.passage.passage_id: h.passage
        for hits in record.retrieval_bundle.hits_by_partition.values()
        for h in hits
    }


def _render_badge(text: str, fg: str, bg: str, border: str) -> None:
    st.markdown(
        f'<span style="display:inline-block;padding:2px 8px;border-radius:999px;'
        f'font-size:0.82rem;font-weight:600;color:{fg};background:{bg};border:1px solid {border};">'
        f"{text}</span>",
        unsafe_allow_html=True,
    )


def _render_report_with_provenance(
    record: RunRecord,
    *,
    key_prefix: str = "rep",
    hide_system_id: bool = False,
) -> None:
    report: PerspectiveReport | None = record.final_report
    if report is None:
        st.warning(
            f"Run status is `{record.status}` (no approved final report). "
            "Inspect candidate drafts in the **Rejected Drafts** tab."
        )
        return

    passages = _passage_lookup(record)
    header_cols = st.columns([3, 1, 1])
    with header_cols[0]:
        st.subheader(report.query_topic)
    with header_cols[1]:
        if not hide_system_id:
            _render_badge(record.system_id, "#334155", "#f1f5f9", "#94a3b8")
    with header_cols[2]:
        fb = report.framing_balance
        fb_txt = f"Framing Δ {fb:.2f}" if fb is not None else "Framing Δ N/A"
        _render_badge(fb_txt, "#0f766e", "#f0fdfa", "#14b8a6")

    st.markdown(
        f'<div style="background:#f8fafc;border-left:4px solid #64748b;padding:12px 16px;'
        f'border-radius:6px;margin-bottom:12px;">'
        f"<strong>Neutral Framing:</strong><br>{report.neutral_framing}</div>",
        unsafe_allow_html=True,
    )

    if report.coverage_gaps:
        st.info("Coverage gaps noted: " + " | ".join(report.coverage_gaps))

    # Collect every provenance trace for the clickable inspector below.
    claim_choices: list[tuple[str, ProvenanceTrace, str]] = []

    if not report.fronts:
        st.info(
            "Single merged neutral summary (no separate stance fronts; "
            "option-only metrics SCS and stance divergence are **N/A**)."
        )
        last_audit = record.attempts[-1].audit_report if record.attempts else None
        if last_audit and last_audit.provenance_traces:
            st.markdown("**Claim-level Provenance:**")
            for idx, tr in enumerate(last_audit.provenance_traces, 1):
                st.markdown(format_claim_html(tr), unsafe_allow_html=True)
                claim_choices.append((f"Summary Claim {idx}: {tr.claim_span[:70]}", tr, "neutral"))
    else:
        cols = st.columns(len(report.fronts))
        for col, front in zip(cols, report.fronts):
            colors = partition_colors(front.partition_id)
            with col:
                st.markdown(
                    f'<div style="border-top:4px solid {colors["border"]};background:{colors["bg"]}33;'
                    f'padding:10px 12px;border-radius:6px;margin-bottom:8px;">'
                    f'<strong style="color:{colors["fg"]};">Partition {front.partition_id}: '
                    f"{front.stance_label}</strong></div>",
                    unsafe_allow_html=True,
                )

                def _render_item_group(title: str, items: list[DocumentedItem]) -> None:
                    st.markdown(f"**{title}**")
                    for item in items:
                        badge = format_scs_badge(item.scs)
                        meta = [m for m in (item.speaker, item.outlet, item.published_date) if m]
                        meta_str = f" — *{' · '.join(meta)}*" if meta else ""
                        st.markdown(f"- `{item.item_id}`{meta_str}")
                        _render_badge(badge["text"], badge["fg"], badge["bg"], badge["border"])
                        if item.provenance_trace:
                            for t_idx, tr in enumerate(item.provenance_trace, 1):
                                st.markdown(format_claim_html(tr), unsafe_allow_html=True)
                                label = f"[{front.partition_id} · {item.item_id}#{t_idx}] {tr.claim_span[:65]}"
                                claim_choices.append((label, tr, front.partition_id))
                        else:
                            st.write(item.statement)
                        if item.projected_consequence:
                            src_tag = f" *(attributed to {item.consequence_source_id})*" if item.consequence_source_id else ""
                            st.caption(f"Source-attributed consequence{src_tag}: {item.projected_consequence}")

                if front.reactions:
                    _render_item_group("Documented Reactions", front.reactions)
                if front.proposals:
                    _render_item_group("Source-Proposed Solutions", front.proposals)
                else:
                    st.caption("Proposal status: `no_proposal_found_in_retrieved_evidence`")

    st.divider()
    st.markdown("### Clickable Provenance Source Inspector")
    legend = " &nbsp; ".join(
        f'<span style="text-decoration:{v["decoration"]};color:{v["fg"]};background:{v["bg"]};'
        f'padding:2px 6px;border-radius:3px;">{v["symbol"]} {v["label"]}</span>'
        for v in PROVENANCE_STYLES.values()
    )
    st.markdown(legend, unsafe_allow_html=True)

    if claim_choices:
        labels = [c[0] for c in claim_choices]
        selected_idx = st.selectbox(
            "Select a claim span to inspect its exact source evidence:",
            options=list(range(len(labels))),
            format_func=lambda i: labels[i],
            key=f"{key_prefix}_claim_select",
        )
        _, trace, part_id = claim_choices[selected_idx]
        mcols = st.columns(5)
        mcols[0].metric("Type", trace.provenance_type)
        mcols[1].metric("n-gram", trace.ngram_len)
        mcols[2].metric("Cosine", f"{trace.cosine_sim:.3f}" if trace.cosine_sim is not None else "—")
        mcols[3].metric("NLI Entail", f"{trace.nli_entailment_prob:.3f}" if trace.nli_entailment_prob is not None else "—")
        mcols[4].metric("Attn Cov", f"{trace.attention_coverage:.3f}" if trace.attention_coverage is not None else "—")
        if trace.factoid_flags:
            st.warning(f"FACTOID mismatch flags: {', '.join(trace.factoid_flags)}")

        src_passage = passages.get(trace.source_id or "")
        if src_passage is not None:
            st.caption(
                f"Source: `{src_passage.passage_id}` | Partition `{src_passage.partition_id}` | "
                f"{src_passage.title} | Offsets `{trace.char_offset}`"
            )
            highlighted = highlight_source_span(src_passage.text, trace.char_offset, src_passage.partition_id)
            st.markdown(
                f'<div style="background:#ffffff;border:1px solid #cbd5e1;padding:14px 16px;'
                f'border-radius:6px;line-height:1.65;">{highlighted}</div>',
                unsafe_allow_html=True,
            )
        else:
            st.info("No matching source passage found for this claim (`UNGROUNDED`).")
    else:
        st.caption("No claim-level provenance traces attached to this report.")

    if not hide_system_id:
        st.divider()
        exp_cols = st.columns(2)
        exp_cols[0].download_button(
            "Export PerspectiveReport JSON",
            data=report.model_dump_json(indent=2),
            file_name=f"{record.run_id}_report.json",
            mime="application/json",
            key=f"{key_prefix}_dl_report",
        )
        exp_cols[1].download_button(
            "Export Legacy Dilemma Card JSON (Listing 1)",
            data=json.dumps(report.to_legacy_dilemma_card(), indent=2),
            file_name=f"{record.run_id}_dilemma_card.json",
            mime="application/json",
            key=f"{key_prefix}_dl_legacy",
        )


def _render_rejected_drafts(record: RunRecord) -> None:
    st.subheader(f"Attempt History & Audit Trail — `{record.run_id}`")
    if not record.attempts:
        st.info(f"No synthesis attempts logged (status=`{record.status}`, error=`{record.error_message}`).")
        return
    for att in record.attempts:
        audit = att.audit_report
        approved = audit.approved if audit else False
        title = (
            f"Attempt {att.attempt_number} — "
            f"{'APPROVED' if approved else 'REJECTED'} "
            f"({att.latency_s:.2f}s, {att.prompt_tokens}/{att.completion_tokens} tok)"
        )
        with st.expander(title, expanded=not approved):
            if audit:
                if audit.rejection_reasons:
                    st.error("Rejection reasons:\n- " + "\n- ".join(audit.rejection_reasons))
                if audit.ungrounded_claims:
                    st.markdown("**Struck-through Ungrounded Claims:**")
                    for claim in audit.ungrounded_claims:
                        fake_tr = ProvenanceTrace(claim_span=claim, provenance_type="UNGROUNDED")
                        st.markdown(format_claim_html(fake_tr), unsafe_allow_html=True)
                if audit.scs_details:
                    scs_rows = [s.model_dump() for s in audit.scs_details]
                    st.dataframe(pd.DataFrame(scs_rows), width="stretch")
            if att.candidate_report:
                st.json(att.candidate_report.model_dump(), expanded=False)


def _render_results_dashboard(tables: dict[str, Any]) -> None:
    st.subheader("Saved Experimental Results (`artifacts/tables/`)")
    if not tables:
        st.info("No saved JSON tables found in `artifacts/tables/` yet. Run `perspectivetrace benchmark` first.")
        return

    bench_tables = {
        k: v
        for k, v in tables.items()
        if isinstance(v, dict)
        and isinstance(v.get("systems"), dict)
        and v["systems"]
        and all(isinstance(s, dict) and "denominators" in s for s in v["systems"].values())
    }
    if bench_tables:
        selected = st.selectbox("Select benchmark summary table:", sorted(bench_tables))
        data = bench_tables[selected]
        rows = []
        display_rows = []
        for sys_id, s in data["systems"].items():
            d = s["denominators"]
            fp = s["final_report_provenance"]
            scs = s["scs"]
            div = s["stance_divergence"]
            rows.append(
                {
                    "System": sys_id,
                    "Runs": d["n_runs"],
                    "Approved": d["n_approved_reports"],
                    "Yield": s["valid_report_yield"],
                    "Grounded Rate": fp["grounded_rate"],
                    "Verbatim Rate": fp["verbatim_rate"],
                    "Paraphrase Rate": fp["paraphrase_rate"],
                }
            )
            def _fmt(v: Any) -> str:
                if v == "N/A":
                    return "N/A"
                return "—" if v is None else f"{float(v):.4f}"

            display_rows.append(
                {
                    "System": sys_id,
                    "Runs": d["n_runs"],
                    "Approved": d["n_approved_reports"],
                    "Yield": _fmt(s["valid_report_yield"]),
                    "Rejection Rate": _fmt(s["rejection_rate"]),
                    "Mean Attempts": _fmt(s["mean_attempts"]),
                    "Grounded Rate": _fmt(fp["grounded_rate"]),
                    "Verbatim Rate": _fmt(fp["verbatim_rate"]),
                    "Paraphrase Rate": _fmt(fp["paraphrase_rate"]),
                    "Mean SCS (NLI)": "N/A" if scs == "N/A" else _fmt(scs["mean_scs_nli"]),
                    "SCS+ Rate": "N/A" if scs == "N/A" else _fmt(scs["scs_positive_rate"]),
                    "Stance Divergence": "N/A" if div == "N/A" else _fmt(div["mean_stance_divergence"]),
                    "Framing Δ": _fmt(s["framing"]["mean_framing_balance_delta"]),
                    "Latency (s)": _fmt(s["mean_latency_s"]),
                }
            )
        df = pd.DataFrame(rows)
        st.dataframe(pd.DataFrame(display_rows), width="stretch")

        c1, c2 = st.columns(2)
        with c1:
            yield_chart = (
                alt.Chart(df)
                .mark_bar(color="#0f766e")
                .encode(x="System:N", y=alt.Y("Yield:Q", scale=alt.Scale(domain=[0, 1])), tooltip=["System", "Yield", "Approved", "Runs"])
                .properties(title="Valid Report Yield by System", height=280)
            )
            st.altair_chart(yield_chart, width="stretch")
        with c2:
            df_g = df.dropna(subset=["Grounded Rate"])
            ground_chart = (
                alt.Chart(df_g)
                .mark_bar(color="#6d28d9")
                .encode(x="System:N", y=alt.Y("Grounded Rate:Q", scale=alt.Scale(domain=[0, 1])), tooltip=["System", "Grounded Rate", "Verbatim Rate", "Paraphrase Rate"])
                .properties(title="Final Claim Grounded Rate by System", height=280)
            )
            st.altair_chart(ground_chart, width="stretch")

    st.markdown("### All Artifacts Under `artifacts/tables/`")
    other_name = st.selectbox("Inspect raw JSON artifact:", sorted(tables), key="raw_table_pick")
    st.json(tables[other_name], expanded=False)


def main() -> None:
    st.set_page_config(page_title="PerspectiveTrace — Provenance-Grounded Perspective Reporting", layout="wide")
    st.title("PerspectiveTrace")
    st.caption(
        "Retrieval and provenance-grounded reporting of documented reactions, polarized positions, "
        "and optional source-proposed solutions (CS F469 Information Retrieval, BITS Goa)."
    )

    run_files = load_run_records(DEFAULT_RUNS_DIR)
    all_saved_records = [r for recs in run_files.values() for r in recs]
    queries_dict = load_frozen_queries_all(DEFAULT_QUERIES)
    preset_queries = (queries_dict["dev_queries"] + queries_dict["test_queries"])[:6]
    tables = load_json_tables(DEFAULT_TABLES_DIR)

    with st.sidebar:
        st.header("Run Source")
        source_mode = st.radio("Mode", ["Saved Runs (Instant)", "Live Pipeline"], index=0)
        selected_file = None
        active_records: list[RunRecord] = []
        if run_files:
            selected_file = st.selectbox("Run log file", list(run_files.keys()))
            active_records = run_files[selected_file]
        st.caption(f"Loaded {len(all_saved_records)} RunRecord(s) from `{DEFAULT_RUNS_DIR.name}/`.")

    if "active_record" not in st.session_state:
        st.session_state["active_record"] = active_records[0] if active_records else None

    tabs = st.tabs(
        [
            "1. Ask & Live Pipeline",
            "2. Report & Provenance",
            "3. Rejected Drafts",
            "4. Compare Systems",
            "5. Results Dashboard",
            "6. Blinded Human Eval",
        ]
    )

    with tabs[0]:
        st.subheader("Query & Execution Controls")
        if preset_queries:
            st.markdown("**Frozen MultiOpEd Preset Queries:**")
            chip_cols = st.columns(3)
            for idx, q in enumerate(preset_queries):
                if chip_cols[idx % 3].button(q["query"][:58], key=f"preset_{idx}"):
                    st.session_state["query_input"] = q["query"]

        query_text = st.text_input(
            "Contested policy or editorial query:",
            value=st.session_state.get("query_input", preset_queries[0]["query"] if preset_queries else ""),
            key="query_box",
        )
        c1, c2, c3 = st.columns(3)
        sys_choice = c1.selectbox("System", list(ALL_SYSTEMS), index=list(ALL_SYSTEMS).index("perspectivetrace"))
        mode_choice = c2.selectbox("Retrieval mode", ["dense", "hybrid", "bm25"], index=0)
        use_mock = c3.checkbox("Fast mock NLI (offline demo)", value=False)

        if source_mode == "Saved Runs (Instant)":
            matching = [
                r
                for r in active_records
                if (not query_text or query_text.lower() in r.query_text.lower())
            ]
            pool = matching or active_records
            if pool:
                pick_idx = st.selectbox(
                    "Select saved RunRecord:",
                    options=list(range(len(pool))),
                    format_func=lambda i: f"[{pool[i].system_id}] {pool[i].query_id} ({pool[i].status}) — {pool[i].query_text[:65]}",
                )
                if st.button("Load Selected Saved Run", type="primary"):
                    st.session_state["active_record"] = pool[pick_idx]
                    st.success(f"Loaded `{pool[pick_idx].run_id}`. Switch to **2. Report & Provenance**.")
            else:
                st.info("No saved runs found yet. Switch sidebar mode to **Live Pipeline** or run `perspectivetrace benchmark`.")
        else:
            if st.button("Run Live Pipeline", type="primary"):
                with st.status("Running PerspectiveTrace pipeline...", expanded=True) as status:
                    status.write("Loading BGE-large retriever, DeBERTa NLI, and CPU FLAN-T5 aligner...")
                    stack = _load_live_stack(str(DEFAULT_CONFIG), "bge", use_mock)
                    status.write(f"Executing `{sys_choice}` ({mode_choice}) on query...")
                    logger = RunLogger(DEFAULT_RUNS_DIR / "ui_live_runs.jsonl", stack["cfg"])
                    rec, trace = run_single_system(
                        sys_choice,
                        query_text,
                        config=stack["cfg"],
                        retriever=stack["retriever"],
                        llm=stack["llm"],
                        nli_scorer=stack["nli"],
                        query_id="q-ui",
                        mode=mode_choice,
                        paraphrase_fn=stack["paraphrase_fn"],
                        logger=logger,
                    )
                    st.session_state["active_record"] = rec
                    status.update(label=f"Completed: {rec.status} ({rec.total_latency_s:.2f}s)", state="complete")
                st.json(trace, expanded=False)

    active_rec: RunRecord | None = st.session_state.get("active_record")

    with tabs[1]:
        if active_rec is None:
            st.info("Select a saved run or run a live query in Tab 1.")
        else:
            _render_report_with_provenance(active_rec, key_prefix="main_rep")

    with tabs[2]:
        if active_rec is None:
            st.info("Select a run in Tab 1 to inspect its draft and audit history.")
        else:
            _render_rejected_drafts(active_rec)

    with tabs[3]:
        st.subheader("Side-by-Side System Comparison")
        if not active_records:
            st.info("Load a multi-system benchmark JSONL log in the sidebar to compare systems.")
        else:
            qids = sorted({r.query_id for r in active_records})
            pick_q = st.selectbox("Query ID", qids, key="cmp_qid")
            q_recs = [r for r in active_records if r.query_id == pick_q]
            sys_avail = sorted({r.system_id for r in q_recs})
            if len(sys_avail) < 2:
                st.info("Need at least two systems logged for this query to compare side-by-side.")
            else:
                cc1, cc2 = st.columns(2)
                s_left = cc1.selectbox("Left system", sys_avail, index=0, key="cmp_left")
                s_right = cc2.selectbox("Right system", sys_avail, index=min(1, len(sys_avail) - 1), key="cmp_right")
                r_left = next(r for r in q_recs if r.system_id == s_left)
                r_right = next(r for r in q_recs if r.system_id == s_right)
                left_col, right_col = st.columns(2)
                with left_col:
                    _render_report_with_provenance(r_left, key_prefix="cmp_l")
                with right_col:
                    _render_report_with_provenance(r_right, key_prefix="cmp_r")

    with tabs[4]:
        _render_results_dashboard(tables)

    with tabs[5]:
        st.subheader("Blinded Human Evaluation (5-Point Likert)")
        st.caption(
            "System names are hidden (`Report 1..N`) and topics are deterministically assigned without repeats "
            "per evaluator. Responses append to `artifacts/annotations/human_eval_responses.csv`."
        )
        eval_id = st.text_input("Evaluator ID (e.g., E01):", value="E01", key="eval_id_box")
        queue = build_blinded_eval_queue(all_saved_records, eval_id, max_items=6)
        if not queue:
            st.info("No approved RunRecords available yet for blinded evaluation.")
        else:
            idx = st.selectbox(
                "Assigned Blinded Report:",
                options=list(range(len(queue))),
                format_func=lambda i: f"{queue[i]['blind_label']} — {queue[i]['query_text'][:70]}",
                key="blind_pick",
            )
            item = queue[idx]
            _render_report_with_provenance(item["record"], key_prefix=f"blind_{idx}", hide_system_id=True)
            st.divider()
            with st.form(key=f"eval_form_{idx}"):
                scores: dict[str, int] = {}
                for field_key, prompt in LIKERT_ITEMS:
                    scores[field_key] = st.slider(prompt, min_value=1, max_value=5, value=3)
                notes = st.text_area("Optional comments (e.g., fabricated proposal, subtle framing tilt):")
                submitted = st.form_submit_button("Submit Blinded Rating", type="primary")
                if submitted:
                    saved_csv = append_human_eval_response(
                        DEFAULT_EVAL_CSV,
                        evaluator_id=eval_id,
                        blind_label=item["blind_label"],
                        run_id=item["run_id"],
                        query_id=item["query_id"],
                        hidden_system_id=item["hidden_system_id"],
                        scores=scores,
                        notes=notes,
                    )
                    st.success(f"Saved rating for {item['blind_label']} to `{saved_csv}`.")


if __name__ == "__main__":
    main()
