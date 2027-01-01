# Can a judge learned from 2,000 human headlines pick better training headlines?

Written 31 December 2026, before any judge was trained.

## Idea

In each round, 2,000 of 20,000 articles have a human headline. The model writes 16 candidate headlines for each of these articles, and each candidate is scored against the human one. That gives 32,000 scored examples. A small judge learns from them and then picks one candidate for each of the other 18,000 articles. The human headlines then shape all 20,000 training examples.

## This check

Only the judge is trained, no summarizer. It asks one thing: **are the judge's picks closer to the human headline than what the model writes anyway?**

- **Data:** G0's 16 saved candidates per article of pool B (8 at temperature 0.5, 8 at 0.8), plus its normal beam-search headline, so 17 in all. Seeds 1, 2, 3.
- **Judge's data:** the 2,000 articles whose human headline every arm of a seed uses in round 1. 1,600 to train, 400 to choose between judge versions.
- **Checked on:** the other 18,000 articles of pool B. Their human headlines are used only to score the picks.
- **Target:** the mean of ROUGE-1, ROUGE-2 and ROUGE-L (F1) against the human headline.

**Judge versions,** the best one per seed is chosen by ROUGE-2 of its picks on the 400 articles, before the 18,000 are looked at:

| Version | What it is |
|---|---|
| `neural` | G0 itself with one added score output: it reads the article and a candidate and gives a score. Trained to rank the 17 candidates |
| `features` | gradient-boosted trees on simple numbers: the model's own probability, agreement with the other candidates, copying, length, share of numbers found in the article, whether it is the beam headline |
| `both` | the average of the two scores, each scaled within the article |

## Pass or fail

On the 18,000 articles, **all four must hold**:

1. **Better than the model's normal headline:** ROUGE-2 of the picks is above the beam headline in all 3 seeds, every 95% paired bootstrap interval is above zero, and the mean gain is at least 1.0 point.
2. **Better than a free choice:** the same against the candidate that agrees most with the others, which uses no human headline (all seeds, every interval above zero). Otherwise the human headlines added nothing.
3. **Meaning is not worse:** the mean LaBSE similarity to the human headline is not below that of the beam headline.
4. **No extra invention:** the share of numbers in the headline that are not in the article is at most 1 point above that of the beam headline.

If it fails, the judge idea stops here. If it passes, the next step is the one-round trial against "human last". **Passing does not show that a model trained on the picks is better.**

**Also reported:** copying and length of the picks, and how much of the room between the beam headline and the best of the 17 the judge reaches.

## Known in advance

- Already seen, on 1,500 of these articles with seeds 1 and 2: beam 26.4, random candidate 22.6, most agreed 25.9, best of 16 40.5 (ROUGE-2). The best of 16 is partly luck, so it is not a reachable goal.
- G0 learned from 20,000 human headlines, so round 1 is the easiest round. A pass here says nothing yet about later rounds.
- Training a model to rank candidate summaries is known (SimCLS, SummaReranker). What we have not found is one learned from a few human examples inside a self-training loop.
