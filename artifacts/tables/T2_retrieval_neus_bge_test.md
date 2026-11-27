# T2 retrieval: neus test (30 questions, encoder bge)

Partitions: C, L, R. k_per_partition=3, evidence budget=2400 words, same for partitioned and pooled. Default mode in config: **dense**. Config SHA-256 `fa8bc3b9afe8`, git `4e01761-dirty`.

Recall/nDCG: is the question's own article in the top k of each partition (mean over partitions and questions). Balance: min/max hits per partition in the evidence bundle (1 = even). All sides: share of questions whose pooled bundle has at least one hit from every partition. [a, b] = 95% bootstrap interval over questions; p = paired sign-flip test, partitioned vs pooled balance.

| mode | k | recall@k | nDCG@k | balance partitioned | balance pooled | p | pooled all sides | pooled own-article coverage |
|---|---|---|---|---|---|---|---|---|
| hybrid | 3 | 0.744 [0.62, 0.86] | 0.673 [0.55, 0.78] | 1.000 [1.00, 1.00] | 0.471 [0.37, 0.58] | 0.0001 | 1.000 [1.00, 1.00] | 0.756 [0.64, 0.87] |
| hybrid | 8 | 0.878 [0.78, 0.96] | 0.722 [0.62, 0.82] | 1.000 [1.00, 1.00] | 0.471 [0.37, 0.58] | 0.0001 | 1.000 [1.00, 1.00] | 0.756 [0.64, 0.87] |
| bm25 | 3 | 0.656 [0.53, 0.78] | 0.577 [0.46, 0.69] | 1.000 [1.00, 1.00] | 0.429 [0.37, 0.49] | 0.0001 | 0.967 [0.90, 1.00] | 0.644 [0.52, 0.77] |
| bm25 | 8 | 0.800 [0.69, 0.90] | 0.632 [0.53, 0.73] | 1.000 [1.00, 1.00] | 0.429 [0.37, 0.49] | 0.0001 | 0.967 [0.90, 1.00] | 0.644 [0.52, 0.77] |
| dense | 3 | 0.733 [0.61, 0.84] | 0.702 [0.57, 0.82] | 1.000 [1.00, 1.00] | 0.436 [0.35, 0.53] | 0.0001 | 0.967 [0.90, 1.00] | 0.700 [0.57, 0.82] |
| dense | 8 | 0.856 [0.76, 0.94] | 0.749 [0.64, 0.85] | 1.000 [1.00, 1.00] | 0.436 [0.35, 0.53] | 0.0001 | 0.967 [0.90, 1.00] | 0.700 [0.57, 0.82] |
