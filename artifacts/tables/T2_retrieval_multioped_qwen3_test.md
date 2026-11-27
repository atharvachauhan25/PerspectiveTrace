# T2 retrieval: multioped test (30 questions, encoder qwen3)

Partitions: A, B. k_per_partition=3, evidence budget=2400 words, same for partitioned and pooled. Default mode in config: **dense**. Config SHA-256 `fa8bc3b9afe8`, git `4e01761-dirty`.

Recall/nDCG: is the question's own article in the top k of each partition (mean over partitions and questions). Balance: min/max hits per partition in the evidence bundle (1 = even). All sides: share of questions whose pooled bundle has at least one hit from every partition. [a, b] = 95% bootstrap interval over questions; p = paired sign-flip test, partitioned vs pooled balance.

| mode | k | recall@k | nDCG@k | balance partitioned | balance pooled | p | pooled all sides | pooled own-article coverage |
|---|---|---|---|---|---|---|---|---|
| hybrid | 3 | 0.667 [0.50, 0.82] | 0.597 [0.44, 0.74] | 1.000 [1.00, 1.00] | 0.500 [0.38, 0.63] | 0.0001 | 0.933 [0.83, 1.00] | 0.617 [0.47, 0.75] |
| hybrid | 8 | 0.783 [0.65, 0.90] | 0.629 [0.49, 0.75] | 1.000 [1.00, 1.00] | 0.500 [0.38, 0.63] | 0.0001 | 0.933 [0.83, 1.00] | 0.617 [0.47, 0.75] |
| dense | 3 | 0.733 [0.58, 0.87] | 0.635 [0.50, 0.76] | 1.000 [1.00, 1.00] | 0.533 [0.42, 0.66] | 0.0001 | 0.867 [0.73, 0.97] | 0.633 [0.48, 0.77] |
| dense | 8 | 0.817 [0.70, 0.92] | 0.647 [0.53, 0.75] | 1.000 [1.00, 1.00] | 0.533 [0.42, 0.66] | 0.0001 | 0.867 [0.73, 0.97] | 0.633 [0.48, 0.77] |
