# Human headlines last, in every round: does it hold over the whole loop?

Written 31 December 2026, before any of these chains was trained.

**The method is not ours.** Training on machine-made targets first and on real ones last is known (He et al. 2020, arXiv 1909.13788, for translation). The question is whether it undoes what mixing does not undo: the growing copying in a summarizer that is retrained on its own output.

## Arms

BanglaT5-small on headlines, 5 rounds, seeds 1, 2, 3. Every round starts from the original model, gets 1,875 steps, 18,000 headlines written by the previous model of the same chain, and the same 2,000 human pairs.

| Arm | Use of the human pairs |
|---|---|
| `mix` | mixed in. The finished `fix_mix` chain |
| `last` | 1,686 steps on the synthetic pairs, then 189 steps on the human pairs with a new warmup and decay. Exactly the setting of [boost_plan.md](boost_plan.md) |

## Articles

5,000 new test articles, drawn once from the reserve. No model and no analysis has used them, except that 7 of them were among 24 reserve articles used to test the counting of cut-off headlines ([length_plan.md](length_plan.md)); no score was computed on them. The old 2,000 test articles are not used, because "human last" first looked good on them (report section 6).

## The planned test

`last` against `mix` at G5 on the new articles, the two conditions of [fix_plan.md](fix_plan.md):

1. **Copying is lower:** `copy3` lower in all 3 seeds, mean difference more than 2× the seed spread, and every 95% paired bootstrap interval below zero.
2. **ROUGE-2 is no worse:** mean difference zero or higher, and no seed with an interval entirely below zero.

One further step, for the word "better": ROUGE-2 is higher in all 3 seeds **and** the interval of the difference averaged over seeds is above zero.

| Result | What we may say |
|---|---|
| 1, 2 and "better" | With the same human data, giving it last lowers the copying and keeps more ROUGE-2 than mixing over five rounds. |
| 1 and 2 only | It lowers the copying at no measured cost in ROUGE-2. |
| 1 only | It lowers the copying but costs ROUGE-2. |
| 1 fails | The one-round result does not hold over the loop. |

**"Stops the copying"** may be said only if `copy3` of the `last` chain rises by no more than 2 points on average from G0 to G5. Otherwise "reduces".

**Also reported:** every round of `last`; G0, G1 and G5 of `mix`; ROUGE-2 precision and recall, ROUGE-L, LaBSE, number precision and recall, length, the most common opening word; `last` against G0.

## Known in advance

- Already seen: the one-round trial on validation articles with these three seeds (copying 46.5% against 59.4%, ROUGE-2 24.61 against 23.92). The training seeds are therefore not new, only the articles are.
- `last` also restarts the learning rate, which `mix` does not. Without a human-*first* arm we cannot say that order alone is the reason.
- One small model, one dataset, one language.
