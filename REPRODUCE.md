# Reproducing PerspectiveTrace

Every number in the report comes from one of the commands below, in this order. Commands are
written for Windows PowerShell inside VS Code; on Linux/macOS replace `\` in paths with `/` and use
the `.sh` scripts. Times are for a Ryzen 7 8845HS + RTX 4060 Laptop (8 GB).

## 0. Environment (once)

```powershell
git clone -c core.autocrlf=false https://github.com/Nikunj1310/PrespectiveTrace.git
cd PrespectiveTrace
uv venv --python 3.11
uv sync
# GPU torch: uv sync installs the CPU build on Windows. Replace it, then never let uv re-sync it:
uv pip install --reinstall torch --index-url https://download.pytorch.org/whl/cu132
$env:UV_NO_SYNC = "1"          # or add --no-sync to every `uv run`
uv run --no-sync python -c "import torch; print(torch.__version__, torch.cuda.is_available())"   # ...+cu132 True
uv run --no-sync python -m perspectivetrace.cli check-config
uv run --no-sync pytest -q
```

Secrets: set `GROQ_API_KEY` (and optionally `GEMINI_API_KEY`) in the shell. Never commit `.env`.
Hugging Face "symlinks not supported" warnings on Windows are harmless.

## 1. Data (gitignored, never committed)

| Corpus | Get it | Expected SHA-1 |
|---|---|---|
| MultiOpEd (main, A/B issue stance) | `bash scripts/get_multioped.sh` (Git Bash) | `154970e842cf257390d26fd9f86a84efde9be089` |
| NeuS / AllSides (E5, L/C/R outlet lean) | `powershell -ExecutionPolicy Bypass -File scripts\get_neus.ps1` | `8f31da936ce5434100c504c34959eb5ebfc3afcd` |

`ingest` and `ingest-neus` refuse to run if the SHA-1 differs.

## 2. Corpus and indexes (about 10 minutes with the GPU)

```powershell
uv run --no-sync python -m perspectivetrace.cli ingest                       # MultiOpEd: ledger, stats, passages
uv run --no-sync python -m perspectivetrace.cli embed                        # BGE-large, a few minutes on the GPU
uv run --no-sync python -m perspectivetrace.cli build-indexes                # BM25 + FAISS for A, B and pooled

uv run --no-sync python -m perspectivetrace.cli ingest-neus                  # NeuS: 3,066 stories -> 9,189 articles
uv run --no-sync python -m perspectivetrace.cli embed --dataset neus
uv run --no-sync python -m perspectivetrace.cli build-indexes --dataset neus # C, L, R and pooled
```

Outputs to check against the committed copies: `artifacts/manifests/ledger_multioped.json`,
`stats_multioped.json`, `official_split_multioped.json`, `ledger_neus.json`, `queries_neus.json`.
They are deterministic, so `git status` should show no change to them after these commands.

## 3. Retrieval tables

| Table | Command | Output |
|---|---|---|
| Dev selection (22 Nov, 112 dev questions) | `uv run --no-sync python -m perspectivetrace.cli eval-retrieval --split dev --mode dense --k 3` (repeat for bm25 / hybrid, k 3 and 8) | `artifacts/tables/retrieval_dev_*` |
| **T2, MultiOpEd held-out (30 frozen)** | `uv run --no-sync python scripts/run_retrieval_suite.py --split test` | `T2_retrieval_multioped_bge_test.{md,json}` |
| T2 dev rows on the 10 frozen dev questions | `uv run --no-sync python scripts/run_retrieval_suite.py --split dev` | `T2_retrieval_multioped_bge_dev.*` |
| **E5, NeuS 3-way (30 held-out)** | `uv run --no-sync python scripts/run_retrieval_suite.py --split test --dataset neus` | `T2_retrieval_neus_bge_test.*` |
| E4, other encoders (supplementary) | `embed --encoder e5`, `build-indexes --encoder e5`, then `run_retrieval_suite.py --split test --encoder e5 --modes dense hybrid` (same for `qwen3`) | `T2_retrieval_multioped_e5_test.*` |

The held-out split is run once, after `config.yaml` is frozen. Each T2 file records the config
SHA-256 and git revision it was made with. `--encoder hash` is a smoke-test stand-in: its outputs are
gitignored and never reported.

Optional (plan row 26), pooled relevance judgments for the evidence bundles:

```powershell
uv run --no-sync python scripts/build_relevance_pool.py --n-queries 15 --modes dense bm25
# two people fill artifacts\annotation\relevance_annotator_{1,2}.csv (RELEVANCE_GUIDE.md)
uv run --no-sync python scripts/score_relevance_pool.py      # -> artifacts/tables/relevance_pool_scores.json
```

## 4. Frozen questions and reference reports

Committed, don't regenerate: `artifacts/manifests/queries.json` (30 held-out + 10 dev MultiOpEd questions) and
the 5 reference reports. `scripts/freeze_queries.py` and `scripts/build_reference_reports.py` show how they were
made; `tests/test_frozen_queries_and_references.py` checks they are real MultiOpEd questions and text.

## 5. Provenance calibration (about 5 minutes with the GPU)

```powershell
uv run --no-sync python scripts/score_calibration_annotations.py    # kappa 0.72 on the 2 human sheets
uv run --no-sync python scripts/run_real_calibration.py             # BGE + DeBERTa + FLAN-T5 (eager attention)
```

Output: `artifacts/tables/paraphrase_calibration_real.json`; thresholds used in `config.yaml`
`provenance:` (cosine 0.82, NLI 0.50, FLAN-T5 coverage 0.40).

## 6. End-to-end runs

```powershell
uv run --no-sync python -m perspectivetrace.cli run "is the democrats' push for impeachment justified?" --query-id MOE-0021
uv run --no-sync python -m perspectivetrace.cli run "..." --system a1_no_partition     # ablation A1 (pooled)
uv run --no-sync python -m perspectivetrace.cli run "..." --dataset neus                # 3-way corpus
```

`--mode` defaults to `retrieval.default_mode` in `config.yaml` (dense, chosen on dev). Runs append to
`artifacts/runs/cli_runs.jsonl` (gitignored) with the config hash and git revision.

## 7. Live demo feed (demo only, never evaluated)

The presentation script, with preparation and fallbacks, is in [DEMO.md](DEMO.md).

```powershell
uv run --no-sync python scripts/rss_demo_feed.py                             # needs step 2's ingest-neus
uv run --no-sync python -m perspectivetrace.cli embed --dataset rss_demo
uv run --no-sync python -m perspectivetrace.cli build-indexes --dataset rss_demo
uv run --no-sync python -m perspectivetrace.cli retrieve --dataset rss_demo "student loan forgiveness"
```

Items are labelled by their outlet's AllSides lean using `artifacts/manifests/outlet_lean_from_neus.json`,
which is derived from the NeuS data (a domain is kept if it has at least 10 NeuS articles and 90% share one lean).
Items from other outlets are skipped.

## What is never committed

`data/raw/` (both datasets, no redistribution), `data/processed/`, `artifacts/indexes/`, `artifacts/cache/`,
`artifacts/runs/*.jsonl`, anything made with `--encoder hash`, and `.env`.
