# XL-Sum Bengali replication: plan fixed before any result

Written 25 December 2026, before any model was trained on this data.

## Why

The headline study ([report.md](../report.md)) found collapse on ROUGE-2 and a drift toward copying the article. The copying story was found after seeing the results, so it was exploratory. This run tests it on a second dataset with real summaries.

## Hypotheses

- **H1, collapse:** ROUGE-2 falls from G1 to G5.
- **H2, extractive drift:** the share of summary 3-grams copied from the article (`copy3`) rises from G1 to G5.

Each one is confirmed only if all three hold:

1. the change has the predicted sign in all 3 seeds
2. the mean change is more than 2× the spread between seeds (max − min)
3. the 95% paired bootstrap interval over test articles excludes zero in every seed

| Result | Meaning |
|---|---|
| H1 and H2 hold | Collapse through extractive drift replicates. This is the main claim of the paper. |
| Only H1 holds | Collapse replicates; the copying story is specific to headlines. |
| Only H2 holds | The drift is real, but ROUGE-2 does not show harm here. |
| Neither holds | The headline finding does not generalise. Report that. |

Everything else is secondary and descriptive: rare-word recall, length, loss on human summaries, part swaps, repair.

## Design

Same loop, code, metrics and rules as [plan.md](../plan.md). Differences:

| | Headline study | XL-Sum |
|---|---|---|
| Pairs after cleaning | 79,945 | 10,124 |
| Median summary length | 7 words | 22 words |
| Test / validation | 2,000 / 1,000 | 1,012 / 1,012 (official sets) |
| Pools A / B / C | 20,000 / 20,000 / 10,000 | 3,250 / 3,250 / 1,600 |
| Max summary tokens | 16 | 56 |
| Epochs | 3 | chosen once from 3, 6, 10, 15 by G0 validation ROUGE-2, then frozen |
| Repair sizes | 500, 2,000, 4,000 | 500, 1,500 |

## Known limits

- **67% of articles are cut at 512 tokens** (20% in the headline study).
- **G0 will be weaker**, because it sees 3,250 pairs instead of 20,000. Gate 1 still applies: G0 must beat lead-1 and the untuned model on ROUGE-2.
- **The test set is half the size**, so the intervals will be wider.
- **The summary length, epochs and dataset all change together.** A different result cannot be blamed on one of them.

Licence: CC BY-NC-SA 4.0 (dataset card).
