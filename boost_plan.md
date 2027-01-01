# Getting more out of the human headlines: small trial

Written 30 December 2026, before any of these models was trained.

## Why

The headline `ruler` failed its test ([fix_plan.md](fix_plan.md)): it stopped the copying, but ROUGE-2 fell more than with the usual mixing. In the first study, 2,000 human pairs given **after** the loop helped more than 10% human pairs mixed into every round ([report.md](report.md), section 6: ROUGE-2 23.65 against 23.18, copying 46.8% against 61.1%). That was noticed after the fact. So the question here is how to *use* the human pairs, not how many there are.

This trial only picks a method. **It is not evidence for the paper's claim.** The evidence has to come from a later test with new seeds and new test articles.

## What is compared

One round, the fifth, for seeds 1, 2 and 3. Every model starts from the original BanglaT5-small and sees the same data: 18,000 headlines written by the round-4 model of the `mix` chain, and the same 2,000 human pairs. Every model gets 1,875 steps in total.

| Version | How the human pairs are used |
|---|---|
| `mix` (baseline) | mixed in with equal weight. This is the finished `fix_mix` G5 model |
| `weight3`, `weight9` | mixed in, each human headline counts 3 or 9 times as much in the loss |
| `last` | 1,686 steps on the 18,000 synthetic pairs, then 189 steps on the 2,000 human pairs |
| `contrast_b0.1`, `contrast_b0.3` | as `last`, but the final 189 steps also teach the model to prefer the human headline to the previous model's headline for the same article |

**Weight:** the loss is the weighted mean over tokens, so the size of the updates stays comparable.

**Contrast:** loss = cross-entropy on the human headline − log σ(β · [(log p(human) − log p(model's)) − the same gap before this stage]). This is the DPO/SPIN loss plus the usual loss. The model's headline is the one the previous round already wrote for that article, so it costs no extra generation and no extra human data. Pairs where the two headlines are the same are left out of the second term. β is 0.1 or 0.3.

These are all the settings. No others are added after seeing results without saying so.

## How the winner is chosen

On the 1,000 **validation** articles only. The test set is not used.

A version can win only if all of these hold against `mix`:

1. `copy3` is lower in all 3 seeds.
2. ROUGE-2 is higher in at least 2 of 3 seeds, and by at least 0.3 points on average.
3. The share of headline words that are not in the article is no higher than in the human headlines, as a rough guard against invention.

Among those, the highest mean ROUGE-2 wins. If versions are within 0.2 points of the best, the one with the lowest copying wins.

If none qualifies, that is reported and the long test is not started.

**Also reported:** ROUGE-2 precision and recall (to see whether a gain is only a change in length), ROUGE-L, LaBSE, number precision and recall, length, and G0 on the same articles.

## Known in advance

- One round cannot show whether a gain grows or shrinks over the loop.
- Differences under about 0.5 points of ROUGE-2 are within noise for one seed.
- Weighting human data more is not new (He et al. 2025, arXiv 2502.18049), and neither is the contrast loss (SPIN).
- These come after five other fixes (`sample`, `pick`, `ruler`, `encoder`, `both`). All must be reported.
