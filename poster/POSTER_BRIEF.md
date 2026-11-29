# PerspectiveTrace — A0 Portrait Presentation Poster Brief (841mm × 1189mm)

**Venue:** CS F469 Information Retrieval Course Presentation (Dr. Amitava Das, BITS Pilani, Goa Campus) · **Date:** 30 November 2026
**Team:** Nikunj Goyal · Aaditya Singh · Atharva Chauhan

---

## 1. Visual Mandate — ONE Continuous Flowing Narrative (NO Boxed Format)

- **Page Spec:** Single-page A0 Portrait `@page { size: 841mm 1189mm; margin: 0; }`, locked `width: 841mm; height: 1189mm; overflow: hidden;` (`Pages: 1` required in `pdfinfo`).
- **Ban Boxed Cards:** Do **NOT** trap text, figures, and findings inside separate bordered rectangular cards. Make the entire A0 sheet feel like **one unified engine stream** flowing cleanly top-to-bottom on an open editorial paper canvas:
  - A continuous visual backbone (twin **Teal `#0f766e`** Partition A stream + **Violet `#6d28d9`** Partition B stream) weaves through the whole poster, linking:
    1. **Hero & 5-Second Hook** (`#0f172a` masthead + twin flowing rails)
    2. **Why Pooled RAG Breaks → How Partitioned Retrieval Fixes Balance (`F2`)**
    3. **How the Verification Engine Works (`SVG Pipeline` + Real `vim` Code `vim_code_actual.png` with Callouts)**
    4. **Inside the Live System (`ui_dashboard_real.png` + `terminal_actual.png` + Annotated `MOE-0808` Run + `F4` SCS Plot)**
    5. **Held-Out 30-Query Evidence (`T3/T4` Benchmark + `F3` + `F6` + HILT `765` + Cross-Vendor Judge)**
    6. **Counterfactual & Human Eval Slots + Course Concepts & Honest Credits**
- **Tone:** Sharp, conversational presentation language (like explaining your live system at a conference booth), bold headline insights, crisp pointer callouts directly annotating the real screenshots so reviewers immediately see *what is happening where*.
- **Neutral Palette ONLY (No red/blue ideology):** Slate `#0f172a`/`#334155`/`#64748b`, Partition A Teal `#0f766e`, Partition B Violet `#6d28d9`, Verified Emerald `#047857`, Diagnostic Amber `#b45309`.

---

## 2. Verified Assets in `poster/assets/` (Exact Pixel Dimensions & Callout Targets)

| Asset File | Exact Pixels | Placement & Pointer Callouts |
|---|---|---|
| `assets/F2_stance_balance.png` | `11095 × 1263` (~`8.8:1`) | Full-width panoramic retrieval band (`width: 100%; height: auto;`) |
| `assets/ui_dashboard_real.png` | `3040 × 1882` (`1.62:1`) | Live Streamlit Tab 2 Provenance Inspector (`test_sweep_proxy-sol_dense.jsonl`, `b1_single_pool` impeachment audit): callout pointers to (1) Teal Front A vs Violet Front B split, (2) green verbatim underline + quote marker, (3) amber `SCS -0.00 / -0.78 · Review Attribution`, (4) teal `SCS +0.96 · Distinct`, (5) crimson strike-through ungrounded rejection |
| `assets/vim_code_actual.png` | `1460 × 880` (`1.66:1`) | Separate `gnome-terminal` running `vim -O` split: pointer callouts to (1) left `scs.py` `compute_scs()` Eq. 2–3 (`phi_own - max phi_other`), (2) right `graph.py` `audit.approved` & bounded `retries < max_repairs` (`max_repairs=2`) loop |
| `assets/terminal_actual.png` | `1320 × 840` (`1.57:1`) | Real `gnome-terminal` verification shell: pointer callouts to (1) `120 passed in 8.04s`, (2) `check-config` SHA-256 `86a2beedf378...`, (3) `perspectivetrace-MOE-0808-r0` audit (`10/10 VERBATIM`, Front A honest `no_proposal_found_in_retrieved_evidence`, SCS `+0.536 / +0.455 / +0.974 / +0.990`) |
| `assets/F4_scs_distribution.png` | `1788 × 1167` (`1.53:1`) | SCS NLI margin boxplot across `B1`, `P`, `A1`, `A2`, `A3` (`SCS=0` threshold) |
| `assets/F3_provenance_coverage.png` | `1888 × 1213` (`1.56:1`) | 1st-draft vs final claim provenance breakdown across all 6 systems |
| `assets/F6_quality_vs_latency.png` | `1871 × 1176` (`1.59:1`) | Grounded rate vs mean latency trade-off (`E9`) |

---

## 3. Exact Locked Numbers & Citations (`poster/brief_data.json` + `AGENTS.md`)

- **Retrieval (`T2`, dense default `k=3`, matched 2,400-tok budget):**
  - MultiOpEd (`A/B`): `Recall@3 = 0.800 [0.68, 0.92]`, `nDCG@3 = 0.707 [0.58, 0.82]`, Partitioned Balance = `1.000` vs Pooled = `0.563` (`p = 0.0001`).
  - NeuS (`L/C/R`): `Recall@3 = 0.733 [0.61, 0.84]`, `nDCG@3 = 0.702 [0.57, 0.82]`, Partitioned Balance = `1.000` vs Pooled = `0.436` (`p = 0.0001`).
- **Calibrated Paraphrase Verifier:** 50 pairs, blind 2-annotator `κ = 0.72` (86% agreement), thresholds BGE `≥0.82`, NLI `≥0.50`, FLAN-T5 cross-attention `≥0.40` + FACTOID guard → `F1 = 0.8571`.
- **6-System Test Benchmark (30 Held-Out Queries, 180 Runs, Frozen `gpt-6-sol`):**
  - `b1_single_pool` (`30/30`): Yield `1.000`, Final Grounded `0.358 [0.285, 0.429]`, Mean SCS `0.346 [0.210, 0.479]`, Stance Div `0.433`, Lat `52.1s`.
  - `b2_neutral_merge` (`30/30`): Yield `1.000`, Final Grounded `0.169 [0.092, 0.264]`, Mean SCS **`N/A`**, Stance Div **`N/A`**, Lat `22.7s`.
  - **`perspectivetrace` (`P`) (`24/30`):** Yield **`0.800 [0.667, 0.933]`**, Final Grounded **`1.000 [1.000, 1.000]`**, Mean SCS **`0.572 [0.488, 0.655]`** (`89.7%` positive), Stance Div `0.447`, Lat `202.3s`. (Repair lifts 1st-draft `0.713` → `1.000` final).
  - `a1_no_partition` (`22/30`): Yield `0.733`, Grounded `1.000`, Mean SCS `0.504 [0.420, 0.582]`, Stance Div `0.472`, Lat `206.7s`.
  - `a2_no_provenance` (`30/30`): Yield `1.000`, Grounded `0.723 [0.674, 0.773]`, Mean SCS `0.660 [0.576, 0.733]`, Stance Div `0.531`, Lat `102.2s`.
  - `a3_strict_scs` (`16/30`): Yield `0.533`, Grounded `1.000`, Mean SCS `0.680 [0.613, 0.760]` (`100%` positive), Stance Div `0.435`, Lat `226.4s`. (Strict gate drops yield by `-0.267, p=0.001`).
- **Paired Deltas vs `P`:** Grounded `+0.657` over `B1` (`p=0.000`), `+0.851` over `B2` (`p=0.000`), `+0.235` over `A2` (`p=0.000`); SCS `+0.269` over `B1` (`p=0.008`).
- **HILT & Cross-Vendor Judge:** `765` ungrounded claims caught across 180 runs (`278` geographic, `271` other, `122` acronym, `34` numeric, `33` voice, `27` time) — `0` remain in approved `P`. Judge (`qwen/qwen3.8-27b`, `n=60`): `P` hits `5.00/5` clarity, attribution, fidelity, proposal honesty (`4.78` balance); `B2` gets `5.00` fluency despite `0.169` grounding.
- **Swappable Stage 06 Slots (Preserve Exact HTML Markers!):**
  - `<!-- SLOT:WALLAT_START -->` Default text: `Wallat Counterfactual Faithfulness Suite (IN PROGRESS: 46/90 cases completed on fixed retrieval bundles)` `<!-- SLOT:WALLAT_END -->`
  - `<!-- SLOT:HUMAN_STUDY_START -->` Default text: `Blinded 5-Likert Human Study (SCHEDULED: Streamlit Tab 6 · Krippendorff α + correlation vs NLI & Judge)` `<!-- SLOT:HUMAN_STUDY_END -->`
- **Mandatory Citation Precision (`AGENTS.md`):**
  - MultiOpEd (`Liu et al., NAACL 2021`): pairwise YES/NO (`A/B`), NOT Left/Right.
  - NeuS (`Lee et al., NAACL 2022`): AllSides outlet `L/C/R`.
  - Pretrained `BAAI/bge-large-en-v1.5`: *partitioned dense retrieval*, NOT contrastive training.
  - TraceAlign (`Das, Jain, & Chadha, 2025`, `arXiv:2508.02063`): BCI is corpus rarity $-\sum\log P_{\text{train}}$; SCS adapts BCI's role to NLI (`SCS_lex` keeps BCI form); no CBD loss / Prov-Decode.
  - OLMoTrace (`Liu et al., 2025`, `arXiv:2504.07096`): inference-time retrieved subsets only.
  - FACTOID (`Rawte et al., TrustNLP 2025`, `arXiv:2403.19113`) · HILT (`Rawte et al., EMNLP 2023`, `arXiv:2310.04988`) · Wallat et al. (`ICTIR 2025`, `arXiv:2412.18004`) · AutoJourn (`Ghosh et al., 2026`, `arXiv:2607.18983`).
