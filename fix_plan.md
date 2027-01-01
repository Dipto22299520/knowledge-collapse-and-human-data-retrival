# Ruler experiment on headlines: plan fixed before any result

Written 29 December 2026, before any of these chains was trained.

## Why

On XL-Sum ([xlsum/fix_plan.md](xlsum/fix_plan.md)) our planned main method, `both`, failed. One of its parts, `ruler`, passed the same test on its own. Two problems keep that from being a result:

1. `ruler` was one of five arms, and we singled it out after seeing the results.
2. The XL-Sum starting models were already faulty: about 91% of their summaries open with a form of "বাংলাদেশ" (humans: 23%). Training three times longer did not fix this.

So the ruler is tested again here, on headlines, **as the only main method, named in advance**. Headline models checked so far (4,000 and 8,000 human pairs, 1,875 steps) do not have the opening problem.

## Arms

BanglaT5-small on the headline data, 5 rounds, seeds 1, 2, 3. In each round 2,000 of the 20,000 pairs keep their human headline: the same pairs in every arm.

| Arm | Training headlines for the other 90% |
|---|---|
| `mix` (baseline) | beam search |
| `ruler` (**main method**) | 16 sampled, one kept by the choice rule with the ruler |
| `human` (control, no loop) | none: the 2,000 human pairs of round 5 alone, same number of steps as one round |

The choice rule, the ruler, the sampling and every constant are **exactly** those of the XL-Sum run. Nothing is retuned for headlines. Training settings are those of the headline study ([config.yaml](config.yaml)). Starting models are retrained on this machine (`fix_base`), so all arms share one machine and one starting model per seed. `pick` (no ruler) may be added later; if so, it is reported as added after these results.

## The planned test

`ruler` against `mix` at G5, on the 2,000 test articles. **Success needs both:**

1. **Copying is lower.** `copy3` is lower in all 3 seeds, the mean difference is more than 2× the seed spread (max − min), and the 95% paired bootstrap interval is below zero in every seed.
2. **ROUGE-2 is no worse.** The mean difference is zero or higher, and no seed has a 95% interval that lies entirely below zero.

| Result | What we may say |
|---|---|
| 1 and 2 hold | With the same human data, the ruler reduces the copying at no measured cost in ROUGE-2. |
| Only 1 holds | It reduces copying but costs overlap with human headlines. |
| 1 fails | It does not work on headlines. Report it. |

## Also reported, whatever they show

- `ruler` against `human`: is the synthetic data worth using at all?
- `ruler` at G5 against G0: does the ruler prevent the damage, or only reduce it? "Prevents" is allowed only if ROUGE-2 passes condition 2 against G0 as well.
- **Side effects by round:** share of summaries that open with the most common first word, and share of summary words that do not occur in the article. The second cannot tell a paraphrase from an invention, so false statements need human raters.
- **Health check:** if the most common first word opens more than 10% of a G0's test headlines, the run stops and nothing is claimed from it.

## Limits known in advance

- The ruler selects on `copy3` and filters on numbers, so gains on `copy3` and number precision are not evidence of better headlines.
- Headlines have about 8 words, so about 6 three-word sequences. `copy3` is coarse for a single headline.
- One small model (60M parameters), one language.
- **What was seen before this plan:** the full XL-Sum results; the earlier headline chains from the server, including mixing with 10% human data (3 seeds: copying 51% at G1 and 61% at G5, ROUGE-2 24.9 and 23.2); and one selection step on 1,000 **validation** articles with a model trained on 8,000 human pairs (copying 41.9% for beam search and 27.0% for the ruler, against 24.1% for humans). No setting was changed because of that step.

## Changes

- **30 December 2026, during seed 2:** the run was stopped and resumed once, after adding a line that frees cached GPU memory before each training. Training had been running up to 10 times slower. No setting changed.
- **30 December 2026, during seed 3:** stopped and resumed a second time, for the same reason. Cached memory is now also freed before generation and scoring. No setting changed.
