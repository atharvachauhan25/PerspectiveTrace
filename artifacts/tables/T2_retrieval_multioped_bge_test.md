# T2 retrieval: multioped test (30 questions, encoder bge)

Partitions: A, B. k_per_partition=3, evidence budget=2400 words, same for partitioned and pooled. Default mode in config: **dense**. Config SHA-256 `fa8bc3b9afe8`, git `4e01761-dirty`.

Recall/nDCG: is the question's own article in the top k of each partition (mean over partitions and questions). Balance: min/max hits per partition in the evidence bundle (1 = even). All sides: share of questions whose pooled bundle has at least one hit from every partition. [a, b] = 95% bootstrap interval over questions; p = paired sign-flip test, partitioned vs pooled balance.

| mode | k | recall@k | nDCG@k | balance partitioned | balance pooled | p | pooled all sides | pooled own-article coverage |
|---|---|---|---|---|---|---|---|---|
| hybrid | 3 | 0.700 [0.53, 0.85] | 0.627 [0.47, 0.77] | 1.000 [1.00, 1.00] | 0.570 [0.45, 0.69] | 0.0001 | 0.967 [0.90, 1.00] | 0.733 [0.58, 0.85] |
| hybrid | 8 | 0.833 [0.70, 0.93] | 0.667 [0.54, 0.79] | 1.000 [1.00, 1.00] | 0.570 [0.45, 0.69] | 0.0001 | 0.967 [0.90, 1.00] | 0.733 [0.58, 0.85] |
| bm25 | 3 | 0.550 [0.40, 0.70] | 0.497 [0.35, 0.64] | 1.000 [1.00, 1.00] | 0.467 [0.34, 0.60] | 0.0001 | 0.867 [0.73, 0.97] | 0.533 [0.38, 0.67] |
| bm25 | 8 | 0.650 [0.50, 0.80] | 0.523 [0.39, 0.65] | 1.000 [1.00, 1.00] | 0.467 [0.34, 0.60] | 0.0001 | 0.867 [0.73, 0.97] | 0.533 [0.38, 0.67] |
| dense | 3 | 0.800 [0.68, 0.92] | 0.707 [0.58, 0.82] | 1.000 [1.00, 1.00] | 0.563 [0.45, 0.67] | 0.0001 | 0.967 [0.90, 1.00] | 0.767 [0.63, 0.88] |
| dense | 8 | 0.850 [0.75, 0.93] | 0.703 [0.59, 0.80] | 1.000 [1.00, 1.00] | 0.563 [0.45, 0.67] | 0.0001 | 0.967 [0.90, 1.00] | 0.767 [0.63, 0.88] |
