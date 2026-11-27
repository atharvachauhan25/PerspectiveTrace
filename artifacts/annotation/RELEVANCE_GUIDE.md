# Relevance judging guide (pooled evidence bundles, plan row 26)

Optional, after the T2 table: it checks what the automatic gold (the question's own article) misses.
Two people judge **independently**: one fills `relevance_annotator_1.csv`, the other
`relevance_annotator_2.csv` (same passages, different order). Don't open
`artifacts/manifests/relevance_pool.json` (it says which system retrieved what).

For each row, read the QUESTION and the PASSAGE and put one number in `relevance`:

- **2 = directly relevant:** the passage argues for or against an answer to this question, or gives a fact
  someone would cite when answering it.
- **1 = partly relevant:** same issue or story, but it doesn't bear on the answer (background, a side point,
  a different aspect of the topic).
- **0 = not relevant:** a different issue, or only shares words with the question.

Rules:
- Judge relevance only, not whether you agree with the passage or whether it is true.
- One-sided passages are fine: a passage arguing only "no" is still a 2.
- Unsure between two grades? Pick the lower one and write why in `note`.

Save as **CSV UTF-8** in Excel. When both sheets are done:

```powershell
uv run --no-sync python scripts/score_relevance_pool.py
```

It prints agreement (kappa) and lists any 2-vs-0 splits to decide together, then writes
`artifacts/tables/relevance_pool_scores.json` with precision and nDCG per system.
