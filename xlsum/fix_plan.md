# Fix experiment: plan fixed before any result

Written 29 December 2026, before any of these chains was trained.

## Why

Mixing 10–20% human summaries into each round did not stop the copying on headlines ([report.md](../report.md), section 7). This experiment asks whether the **same** 10% human data works better when it is used differently.

## Arms

BanglaT5-small on XL-Sum Bengali, 5 rounds, seeds 1, 2, 3. In each round 325 of the 3,250 pairs keep their human summary. These are the same pairs in every arm.

| Arm | Training summaries for the other 90% | Encoder is updated by |
|---|---|---|
| `mix` (baseline) | beam search | all examples |
| `sample` | one sampled summary | all examples |
| `pick` | 16 sampled, one kept by the choice rule below, without the ruler | all examples |
| `ruler` | 16 sampled, one kept by the choice rule, with the ruler | all examples |
| `encoder` | beam search | human examples only |
| `both` | as `ruler` | human examples only |
| `human` (control, no loop) | none: the 325 human pairs alone, same number of steps | human examples |

- **Choice rule:** drop candidates that contain a number missing from the article (if all do, keep all). Of the rest, keep the one with the highest mean word overlap with the article's other candidates.
- **The ruler** uses only the copying rates of that round's 325 human summaries. Articles are ranked by the mean copying of their 16 candidates, and the r-th article gets the r-th human quantile as its target. Only candidates within 0.1 of the closest one stay available to the choice rule.
- **Sampling:** top-p 0.95, with 8 candidates at temperature 0.5 and 8 at 0.8. `sample` uses temperature 0.5. Test summaries always use beam search with 4 beams, as in the main study.
- **Encoder protection:** the encoder output is detached for synthetic examples. The embedding table is shared with the decoder, so it still learns from all examples.
- **Everything else** (epochs, learning rate, pools, metrics) is as in the XL-Sum replication. The starting models are retrained on this machine (`fix_base`), so all arms share one machine and one starting model per seed.

## The planned test

For `both`, `ruler`, `encoder`, `pick` and `sample`, each compared with `mix` at G5 on the 1,012 test articles.

**Success needs both:**

1. **Copying is lower.** `copy3` is lower in all 3 seeds, the mean difference is more than 2× the seed spread (max − min), and the 95% paired bootstrap interval excludes zero in every seed.
2. **ROUGE-2 is no worse.** The mean difference is zero or higher, and no seed has a 95% interval that lies entirely below zero.

`both` is the main method. The others show which part does the work.

| Result for `both` | What we may say |
|---|---|
| 1 and 2 hold | The same human data, used differently, reduces the copying at no measured cost in ROUGE-2. |
| Only 1 holds | It reduces copying but costs overlap with human summaries. |
| 1 fails | The fix does not work. Report it. |

## Three checks that decide whether it matters

- **Against `sample`:** if `ruler` does not copy less than `sample`, plain sampling is enough.
- **Against `pick`:** if `ruler` does not copy less than `pick`, careful choosing is enough and the ruler adds nothing.
- **Against `human`:** if `both` does not beat the 325 human pairs alone on ROUGE-2, the synthetic data is not worth using. Same rule as above. Report either way.

## Limits known in advance

- The ruler selects on `copy3` and we then measure `copy3`. A drop on that metric alone is not evidence of better summaries. ROUGE-2, LaBSE, number precision and human ratings carry that question.
- The same holds for number precision, because the choice rule filters on numbers. It also checks only numbers, not other facts. Only half of the numbers in the human summaries checked appear in the article as digits, so the filter is stricter than human writers are.
- One model and one dataset. A larger decoder-only model has no encoder to protect, so only the ruler can be tested there.

## How the choice rule was set

It was tuned once, before any chain was trained, on 400 **validation** articles with the seed 1 starting model. The test set was not used for tuning.

| Rule | Copied 3-grams | ROUGE-2 | Numbers found in the article | LaBSE |
|---|---|---|---|---|
| Beam search | 32.4 | 8.93 | 95.8 | 61.7 |
| First version: 8 candidates at 0.8, no number check, most likely one | 11.2 | 6.07 | 66.8 | 60.5 |
| **Used here** | **12.2** | **7.60** | **100.0** | **62.5** |

The first version invented numbers, so it was replaced. Seven settings were compared in total.

## Changes

None since the first chain started.
