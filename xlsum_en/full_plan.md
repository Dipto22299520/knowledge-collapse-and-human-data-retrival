# Checked human data, full size: plan fixed before any result

Written 1 January 2027, after the results of [checked_plan.md](checked_plan.md) were known and before any model of this study was trained.

## Why

Keeping only the human summaries that pass the check cut the invented numbers from 12.2% to 2.7%, but ROUGE-2 at G5 was 0.6 points lower than with all 2,000 (11.2 against 11.8), so the planned test for "no loss in quality" failed. Two reasons are possible:

- **Less data.** Only 870 to 966 summaries were left per round. In round 1, an equally small random set lost just as much ROUGE-2 (0.54 points), which points this way.
- **The check itself.** Checked summaries may teach something that scores lower. The human test summaries contain unsupported facts too, so a model that guesses such facts may sometimes be rewarded for it.

This study separates the two by making the checked set as large as the unchecked one.

## Arm

`full`: as `last` (same G0, pools, seeds, model, 1,686 + 189 steps), but all 2,000 human summaries of a round pass the check of [checked_plan.md](checked_plan.md). They are taken in the same random order as before, until 2,000 have passed, so they include all summaries of `checked`. The articles of the others get a summary from the previous model, like every other article. Rounds 1 to 5, 3 seeds, 15 models.

**The cost of this arm:** 4,217 to 4,436 human summaries are screened per round to find 2,000. Its budget equals that of `last` only if people write with the rule in mind from the start. We say so wherever we report it.

## Planned tests, all at G5

"The three conditions" and "no worse" are those of [checked_plan.md](checked_plan.md).

| | Claim | Test |
|---|---|---|
| **F1** | Checking costs no quality when the amount of data is equal | against `last`: ROUGE-2 no worse |
| **F2** | It still invents less | against `last`: fewer summaries with a number that is not in the article, three conditions |
| **F3** | It still stops the copying | against `mix`: `copy3` lower, three conditions |
| **F4** | The earlier loss came from the smaller set | against `checked`: ROUGE-2 higher in all 3 seeds, and the interval for the seeds averaged is above zero |
| **F5** | The independent judge agrees | against `last`: higher mean entailment score, three conditions |

- **"Checking is free at equal size"** needs F1, F2 and F3.
- **If F1 fails and F4 holds,** both reasons play a part, and we report how much of the loss came back.
- **If F1 and F4 fail,** the check itself costs ROUGE-2, and we correct the paper, which now says that the smaller set seems to be the reason.
- All results are reported, whichever way they go. No further variant of the check will be tried on these test articles for this paper.

Descriptive only: everything listed as such in [checked_plan.md](checked_plan.md).

## Changes

None so far.
