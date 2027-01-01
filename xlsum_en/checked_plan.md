# Human data last, but checked first: plan fixed before any result

Written 1 January 2027, after the English study ([plan.md](plan.md)) was finished and before any model of this one was trained.

## Why

In English, giving the human summaries last stops the copying but makes the model invent: 12.2% of its summaries at G5 have a number that is not in the article (G0 5.9%, mixing 2.7%). A likely reason is the human data. In XL-Sum, 18% of the human summaries have such a number themselves. So far this is a guess. This study tests it, and tests the obvious remedy.

**What is not ours:** dropping training summaries whose names are missing from the article is known to reduce invention in ordinary, one-time training (Nan et al. 2021, arXiv 2102.09130). Training on human data last is known too (He et al. 2020, arXiv 1909.13788). We found no work that checks the small human part inside a repeated loop.

## The check

A human summary passes if every number and every name in it also occurs in the part of the article that the model reads (the first 512 tokens). A name is any word with a capital letter that does not open a sentence; "Khan's" counts as "Khan". Nobody reads anything, and the rule needs no model. Code: `supported()` in [src/english.py](../src/english.py).

Of the 2,000 human summaries per round, 870 to 966 pass.

## Arms

Same G0, pools, seeds, model, settings and number of steps as `last`. In `last`, the model trains for 1,686 steps on 18,000 summaries of the previous model and then for 189 steps on 2,000 human ones.

| Arm | Change from `last` | Models |
|---|---|---|
| `checked` | the 189 steps use only those of the 2,000 that pass. The others are thrown away, not replaced | rounds 1 to 5, 3 seeds |
| `half` | the 189 steps use equally many of the 2,000, drawn at random | round 1 only, 3 seeds |

`checked` therefore uses less than half of the human data of `last` and nothing new. Each human summary is seen about 6 times instead of 3; `half` shows what that alone does.

## Planned tests

"The three conditions" are those of [plan.md](plan.md): the predicted sign in all 3 seeds, a mean of more than 2× the spread between seeds, and a 95% paired bootstrap interval that excludes zero in every seed. "No worse" means a mean difference of zero or higher, with no seed's interval entirely below zero.

| | Claim | Test |
|---|---|---|
| **C1** | It invents less than `last` | share of summaries with a number that is not in the article, G5, `checked` below `last`, three conditions |
| **C2** | It keeps the gain over mixing | G5 against `mix`: `copy3` lower, three conditions, and ROUGE-2 no worse |
| **C3** | It costs no quality | G5 against `last`: ROUGE-2 no worse |
| **C4** | An independent judge agrees | G5 against `last`: higher mean entailment score, three conditions |
| **C5** | The reason is the check, not the smaller set | G1 against `half`: fewer summaries with a number that is not in the article, three conditions |

- **"The check works"** needs C1 and C2.
- **"It undoes the invention"** also needs at most 6.9% at G5 (G0 plus 1 point).
- **If C1 fails,** the paper says that the human data were tested as the reason and that this was not confirmed.
- **If C5 fails,** we cannot separate the check from the smaller set. The effect in round 1 is small (7.6% for `last` against 5.9% for G0), so this can also happen for lack of power.
- All results are reported, whichever way they go.

**The judge (C4)** is needed because the check and the score of C1 use the same rule for numbers. It is `MoritzLaurer/DeBERTa-v3-base-mnli-fever-docnli-ling-2c` (revision `eff31bcd`), which scores whether the article supports the summary (articles cut at 512 tokens). On our 1,000 validation articles it calls 75% of the human summaries supported, 18% when each is paired with another article, and 97% of first sentences. It is weak on numbers: changing every number in a correct summary lowers this only from 79% to 64%. A second judge (`tals/albert-xlarge-vitaminc-mnli`) was tried and dropped, because it did not recognise even copied sentences with our library version.

Descriptive only: names that are not in the article, repeated word pairs, stock phrases, diversity, length, LaBSE, and everything else in [plan.md](plan.md).

## Changes

None so far.
