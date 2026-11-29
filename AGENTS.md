# PerspectiveTrace — Project Rules & Agent Contract

**Course:** CS F469 Information Retrieval (Dr. Amitava Das, BITS Goa) · **Presentation:** 30 Nov 2026
**Goal:** Retrieval and provenance-grounded reporting of documented reactions, polarized positions, and optional source-proposed solutions from polarized news corpora.

---

## 1. Team Ownership & Codebase Map (`src/perspectivetrace/`)

Do not edit another teammate's owned modules without coordinating via PR so branches stay conflict-free:

- **Nikunj Goyal** — Frozen contracts (`schemas.py`), `config.py`, `llm.py`, `run_logger.py`, `cli.py`, Stage 5 LangGraph agents (`agents/decomposer.py`, `agents/synthesizer.py`, `agents/auditor.py`, `agents/graph.py`), Baselines `B1`/`B2`, batch runner, Streamlit clickable-span dashboard, ACL paper assembly & poster.
- **Aaditya Singh** — Corpus adapters & chunking (`data/multioped.py`, `data/chunker.py`, `data/splits.py`), retrieval (`retrieval/bm25_index.py`, `dense_index.py`, `partitioned.py`), `corpus_cli.py`, frozen 30+10 queries (`artifacts/manifests/queries.json`), reproduction guide.
- **Atharva Chauhan** — Stage 3 & 4 provenance/SCS (`provenance/suffix_array.py`, `nli.py`, `scs.py`, `cross_attention.py`, `paraphrase.py`, `calibration.py`), metrics, Wallat counterfactual perturbations, bootstrap CIs, human-study analysis.

---

## 2. Non-Negotiable Research Rules (20 Oct Clarification Controls)

1. **Never Invent Content (Reporting Contract):**
   - Report ONLY documented reactions, positions, and source-proposed solutions present in retrieved passages.
   - If a front's passages express reactions/critiques without a concrete remedy, set `proposals: []` and `proposal_status: "no_proposal_found_in_retrieved_evidence"`.
   - Keep `projected_consequence: null` unless a cited source explicitly predicts an outcome (attributed to that source, never presented as an established fact).
   - Keep `to_legacy_dilemma_card()` compatible with Proposal Listing 1 without fabricating missing consequences or proposals.
2. **Partition Isolation & Bounded Repairs:**
   - `synthesize_front()` must ONLY see passages from its own partition.
   - Retry budget is strictly bounded to `max_repairs = 2` (at most **3 drafts total**).
   - Any non-approved run (`failed_audit`, `insufficient_evidence`, `error`) MUST keep `final_report = None` while saving all candidate attempts in `RunRecord.attempts`.
3. **Diagnostic vs. Strict SCS:**
   - In the main system `P` (`perspectivetrace`), `SCS <= 0` is **diagnostic** (`status = "review_attribution"`) so legitimate shared factual overlap is preserved.
   - Strict `SCS > 0` rejection runs **only** in ablation `A3` (`a3_strict_scs`). Always record `strict_gate_pass` alongside diagnostic status.
4. **Experimental Fairness & Honest Reporting:**
   - All 6 systems (`B1`, `B2`, `P`, `A1`, `A2`, `A3`) MUST use the **same frozen generator** (`qwen/qwen3.8-27b` via `gen-groq-qwen` in `config.yaml`), identical decoding settings (`temperature: 0.2`), and the matched `2,400`-token evidence budget.
   - For `B2` (AutoJourn-style neutral merge), mark option-only metrics (`SCS`, stance divergence) as `N/A` — never `0`.
   - Never drop failed runs from denominators; report explicit denominators (query, run, report, position, claim) and keep `config_hash` + `git_commit` on every `RunRecord`.

---

## 3. Hardware, Data & Security Guardrails

- **RTX 4050 (6 GB VRAM) Sequential Loading:** Never hold `BGE-large`, `DeBERTa-v3-large`, `FLAN-T5-base`, and local Ollama models in VRAM simultaneously. Unload unused PyTorch models (`del model; gc.collect(); torch.cuda.empty_cache()`) between heavy GPU stages.
- **FLAN-T5 Attention:** Always pass `attn_implementation="eager"` when loading `google/flan-t5-base` with `output_attentions=True` under `transformers>=5`.
- **DeBERTa NLI Labels:** Always inspect `model.config.id2label` dynamically (verified: `{0: contradiction, 1: entailment, 2: neutral}`). Never hardcode index `0` or `1` without checking `id2label`.
- **Data & Secret Hygiene:**
  - Never commit `data/raw/MultiOpEd.csv` (no upstream license), `.env`, or raw API keys (`GROQ_API_KEY` and optional `GEMINI_API_KEY` are read solely from environment variables).
  - Never index MultiOpEd gold fields (`original_text`, `replaced_text`, `paragraph`); keep `corpus.fallback_to_paragraph: false`.

---

## 4. Mandatory Paper & Citation Precision

When drafting or auditing the 4-page ACL paper, poster, or docstrings:
- **MultiOpEd (`Liu et al., NAACL 2021`):** Pairwise issue-relative stance (`A` = argues YES, `B` = argues NO), **NOT** AllSides Left/Center/Right ideology.
- **Partitioned Dense Retrieval:** Uses pretrained `BAAI/bge-large-en-v1.5`; describe it as *partitioned dense retrieval*, NOT contrastive training.
- **TraceAlign (`Das, Jain, & Chadha, 2025`, `arXiv:2508.02063`):** Original BCI is a training-corpus rarity score $-\sum \log P_{\text{train}}(t_j)$, NOT NLI. State clearly that SCS adapts BCI's *role* to retrieval-time NLI (and `SCS_lex` keeps BCI's form), and that we did not reproduce `CBD` loss or `Prov-Decode`.
- **OLMoTrace (`Liu et al., 2025`, `arXiv:2504.07096`):** Adapted to inference-time retrieved subsets only, not pretraining corpora.
- **Other Verified IDs:** `FACTOID` (`Rawte et al., TrustNLP 2025`, `arXiv:2403.19113`), `HILT` (`Rawte et al., EMNLP 2023`, `arXiv:2310.04988`), `Wallat et al.` (`ICTIR 2025`, `arXiv:2412.18004`), `AutoJourn` (`Ghosh et al., 2026`, `arXiv:2607.18983`).
- Every number in the paper MUST trace directly to a saved JSON/JSONL artifact under `artifacts/tables/` or `artifacts/runs/`.

---

## 5. Standard Commands & Git Workflow

```bash
uv run pytest -v                                        # Must be green before any commit/PR
uv run python -m perspectivetrace.cli check-config      # Verify config SHA-256 & LLM profile status
uv run python -m perspectivetrace.cli ingest            # Chunk MultiOpEd -> data/processed/
uv run python -m perspectivetrace.cli run "<query>" --system perspectivetrace --mode hybrid --encoder bge
```

Work on feature branches (`<name>/<topic>`) and open PRs into `main`; keep edits minimal and verified on real data, never mocks alone.
