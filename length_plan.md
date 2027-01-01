# Is the ROUGE-2 drop a real loss, or only longer headlines?

Written 31 December 2026, before any of these numbers was computed on the test set.

**Exploratory.** The chains are finished and their scores are known. Also already seen, on 1,000 validation articles: from G0 to G5 of the `mix` chain, ROUGE-2 precision fell by 2.54 points and recall by 0.46.

## Data

The chains whose outputs are on this machine: `mix` (10% human headlines) and `ruler`, seeds 1–3, on the 2,000 test articles. **The chain without human data is on the server and is not covered.** No outputs are regenerated from checkpoints.

## Rule

The three conditions of [plan.md](plan.md) section 9, on the change from G1 to G5 in the `mix` chain: worse in all 3 seeds, mean drop more than 2× the seed spread, and a 95% paired bootstrap interval that excludes zero in every seed. Applied once to ROUGE-2 **recall** and once to ROUGE-2 **precision**.

| Result | What may be said |
|---|---|
| Recall meets the rule | The loss is not only length. |
| Recall fails, precision meets it | The ROUGE-2 drop is mainly longer outputs; ROUGE does not show a content loss. |
| Anything else | Report both, with no claim either way. |

## Also reported, descriptive

- The same for ROUGE-1 and ROUGE-L, for G0 to G5, and for `ruler`. LaBSE and number recall over the same rounds.
- **Cut-offs:** the share of test headlines and of training-pool headlines that hit the 16-token limit without ending. Outputs were saved as normalised text, so they are tokenized again; a headline with more than 15 tokens before the end mark counts as cut. This is checked against the raw tokens of 1,000 validation headlines written again by one model. If the share rises by more than a few points from G0 to G5, it is an open threat to every ROUGE result here.
