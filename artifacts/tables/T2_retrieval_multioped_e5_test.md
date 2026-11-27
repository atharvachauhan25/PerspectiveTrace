# T2 retrieval: multioped test (30 questions, encoder e5)

Partitions: A, B. k_per_partition=3, evidence budget=2400 words, same for partitioned and pooled. Default mode in config: **dense**. Config SHA-256 `fa8bc3b9afe8`, git `4e01761-dirty`.

Recall/nDCG: is the question's own article in the top k of each partition (mean over partitions and questions). Balance: min/max hits per partition in the evidence bundle (1 = even). All sides: share of questions whose pooled bundle has at least one hit from every partition. [a, b] = 95% bootstrap interval over questions; p = paired sign-flip test, partitioned vs pooled balance.

| mode | k | recall@k | nDCG@k | balance partitioned | balance pooled | p | pooled all sides | pooled own-article coverage |
|---|---|---|---|---|---|---|---|---|
| hybrid | 3 | 0.683 [0.52, 0.83] | 0.609 [0.46, 0.74] | 1.000 [1.00, 1.00] | 0.527 [0.40, 0.65] | 0.0001 | 0.933 [0.83, 1.00] | 0.717 [0.57, 0.85] |
| hybrid | 8 | 0.817 [0.68, 0.93] | 0.653 [0.53, 0.77] | 1.000 [1.00, 1.00] | 0.527 [0.40, 0.65] | 0.0001 | 0.933 [0.83, 1.00] | 0.717 [0.57, 0.85] |
| dense | 3 | 0.783 [0.65, 0.90] | 0.701 [0.58, 0.81] | 1.000 [1.00, 1.00] | 0.500 [0.39, 0.61] | 0.0001 | 0.967 [0.90, 1.00] | 0.717 [0.58, 0.83] |
| dense | 8 | 0.833 [0.72, 0.93] | 0.703 [0.59, 0.80] | 1.000 [1.00, 1.00] | 0.500 [0.39, 0.61] | 0.0001 | 0.967 [0.90, 1.00] | 0.717 [0.58, 0.83] |
