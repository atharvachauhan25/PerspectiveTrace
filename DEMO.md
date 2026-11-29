# Running the live demo (30 Nov presentation)

A 5-minute command-line demo in five scenes. Each scene shows one claim of the project. Run everything in the
VS Code terminal (PowerShell) from the repo folder. Full setup is in [REPRODUCE.md](REPRODUCE.md); this file
assumes steps 0–2 of it are done (MultiOpEd and NeuS indexes built with BGE).

Every scene writes a copy of its output to `artifacts\demo\` (gitignored). If something breaks on stage, open the
saved copy instead of re-running.

## The day before (about 20 minutes)

```powershell
cd "C:\Users\AADITYA SINGH\PrespectiveTrace"
$env:UV_NO_SYNC = "1"
git checkout main
git pull
uv run --no-sync python -c "import torch; print(torch.cuda.is_available())"   # must print True
uv run --no-sync pytest -q                                                       # all pass
New-Item -ItemType Directory -Force artifacts\demo | Out-Null
```

1. **Generator key.** `$env:GROQ_API_KEY = "..."` (or have it set in your user environment variables). The
   active generator is `llm.active_generator` in `config.yaml` (`gen-groq-qwen`).
2. **Offline backup generator.** Start Ollama and pull the local model once:
   `ollama pull qwen2.5:7b`. If the Wi-Fi or Groq fails on the day, set `active_generator: gen-local-7b`
   in `config.yaml` (slower, about 30–60 s per run on the 4060).
3. **Run every scene below once.** This downloads and caches all models (BGE, DeBERTa NLI, FLAN-T5), so nothing
   downloads during the talk, and it fills `artifacts\demo\` with backup outputs.
4. **Check the RSS feeds** (scene 5). If a feed fails, replace it under `demo.rss_feeds` in `config.yaml`.

## On the morning of the 30th

```powershell
cd "C:\Users\AADITYA SINGH\PrespectiveTrace"
$env:UV_NO_SYNC = "1"
uv run --no-sync python scripts/rss_demo_feed.py
uv run --no-sync python -m perspectivetrace.cli embed --dataset rss_demo
uv run --no-sync python -m perspectivetrace.cli build-indexes --dataset rss_demo
```

Then pick a topic for scene 5 from today's headlines that the script prints.

Before going on stage, open a terminal, set the variables above, and make the font large (Ctrl + `=` in VS Code).
Close other GPU programs.

## Scene 1: pooled retrieval tilts to one side (about 1 minute)

```powershell
uv run --no-sync python -m perspectivetrace.cli retrieve "should plastic straws be banned?" | Tee-Object artifacts\demo\1_retrieve.txt
```

What to point at: in the **partitioned** block, three passages come from A (argues yes) and three from B (argues
no). In the **pooled** block, with the same token budget, count the A and B labels: usually one side dominates.
Then say the measured number from `artifacts\tables\T2_retrieval_multioped_bge_test.md` (pooled balance
over the 30 held-out questions).

Other dev questions that work well: "do \"sin taxes\" on unhealthy foods work?",
"is privatizing the us postal service a solid solution?". Avoid held-out questions in the demo.

## Scene 2: the full pipeline with provenance (about 1.5 minutes)

```powershell
uv run --no-sync python -m perspectivetrace.cli run "should plastic straws be banned?" --query-id demo-1 | Tee-Object artifacts\demo\2_run.txt
```

Takes about 20–60 s. What to point at:
- `Status: approved` and the number of attempts (a second attempt means the Auditor rejected a draft and the repair
  loop fixed it).
- `Provenance (last attempt)`: how many claims were VERBATIM (exact span found by the suffix array), PARAPHRASE
  (passed cosine 0.82 + NLI 0.50 + FLAN-T5 coverage 0.40) or UNGROUNDED.
- `SCS details`: each position is checked against the partition it claims to come from.
- The dilemma card at the end: each perspective with its cited passage ids.

## Scene 3: ablation, the same question without partitions (about 1 minute)

```powershell
uv run --no-sync python -m perspectivetrace.cli run "should plastic straws be banned?" --query-id demo-1-a1 --system a1_no_partition | Tee-Object artifacts\demo\3_run_a1.txt
```

Compare with scene 2: check in the rehearsal whether the pooled-evidence report covers one side more thinly, cites
fewer passages from one side, or gets rejected for a missing side, and point at whichever difference shows. If both
runs print a `Framing balance delta`, show the two values side by side. If this question shows no visible difference,
pick another dev question in the rehearsal; don't claim a difference the output doesn't show.

## Scene 4: three sides instead of two, NeuS / AllSides (about 45 seconds)

```powershell
uv run --no-sync python -m perspectivetrace.cli retrieve --dataset neus "EPA Moves to Roll Back Obama-Era Regulations on Coal Power Plants" | Tee-Object artifacts\demo\4_neus.txt
```

This is one of the 10 NeuS dev stories (not held-out); another good one is "White House Says It's Working With
Facebook to Combat False COVID-19 Information". Partitioned gives three passages each from L, C and R. Say clearly that L / C / R is the AllSides rating of the
**outlet**, not of the article. The measured result: partitioned balance 1.00 vs pooled 0.43–0.47 across all
three modes on 30 held-out stories (`T2_retrieval_neus_bge_test.md`).

## Scene 5: today's news (about 45 seconds, needs internet)

```powershell
uv run --no-sync python -m perspectivetrace.cli retrieve --dataset rss_demo "<topic from this morning's headlines>" | Tee-Object artifacts\demo\5_rss.txt
```

Optional, if time allows (another 20–60 s):

```powershell
uv run --no-sync python -m perspectivetrace.cli run "<same topic as a question>" --dataset rss_demo --query-id demo-rss
```

Say: these are live headlines and summaries labelled by outlet lean, demo only, never part of the evaluation.
Feed items are short, so reports from them are thinner than from MultiOpEd.

## If something goes wrong

| Problem | Fix |
|---|---|
| `torch.cuda.is_available()` is False | `uv sync` replaced GPU torch. Reinstall the cu132 build (REPRODUCE.md step 0) and keep `$env:UV_NO_SYNC = "1"` |
| Groq error, rate limit or no internet | set `active_generator: gen-local-7b` in `config.yaml` (Ollama must be running), or show `artifacts\demo\2_run.txt` |
| A run is slow on stage | keep talking through scene 1 output; or open the saved file |
| `FileNotFoundError` for an index | the indexes for that dataset aren't built: run `embed` and `build-indexes` with the same `--dataset` |
| RSS feed fails | skip scene 5 or show `artifacts\demo\5_rss.txt` from the day before |
| Hugging Face "symlinks" or HF_TOKEN warnings | harmless, ignore |

## Interactive Streamlit Dashboard (Optional Web View)

To inspect saved reports interactively with clickable `[char_start, char_end)` provenance highlights, diagnostic SCS badges, rejected drafts, side-by-side system comparison, results charts, and blinded human evaluation:

```bash
uv run --no-sync streamlit run src/perspectivetrace/ui/app.py
```

1. **Tab 1 (`Ask & Live Pipeline`):** Pick `"should plastic straws be banned?"` (`MOE-0355`) or `"do \"sin taxes\" on unhealthy foods work?"` (`MOE-0272`).
2. **Tab 2 (`Report & Provenance`):** Click any claim in the Source Inspector to highlight its exact `[char_start, char_end)` interval; export `PerspectiveReport` or Legacy Listing 1 JSON.
3. **Tab 3 (`Rejected Drafts`):** Show struck-through `UNGROUNDED` claims blocked by the Auditor and amber diagnostic SCS badges.
4. **Tab 4–6:** Side-by-side comparison (`perspectivetrace` vs `b1_single_pool` / `b2_neutral_merge`), Results Dashboard (`artifacts/tables/`), and Blinded Human Eval (writes `artifacts/annotations/human_eval_responses.csv`).
