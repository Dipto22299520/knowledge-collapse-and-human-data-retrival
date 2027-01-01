# Three LLMs: rules fixed before any of them was trained

Written 1 January 2027. All results of the small models were known, and so were the ratings of the two LLM judges ([../llm_judge/plan.md](../llm_judge/plan.md)).

**Question:** BanglaT5-small (60M) and BART-base (139M) are small. Does the same happen with models of about 8 billion parameters, from three families?

## Setup

| Family | Model | Parameters |
|---|---|---|
| Qwen | `Qwen/Qwen3-8B-Base` | 8.2B |
| Llama | `meta-llama/Llama-3.1-8B` | 8.0B |
| Gemma | `google/gemma-4-E4B` | 7.9B |

All are base models, not chat models.

- **Data:** the English study (XL-Sum): its 5,000 test articles, and the same 10,000 articles from each of its two pools of 20,000. Half the pool, so that three families fit into the time. The model reads the same text as BART: the first 512 BART tokens.
- **Loop:** G0 learns from 10,000 human summaries. Then five rounds. The pools take turns. Every round starts again from the original model.
- **Arms:** `mix` (1,000 human summaries mixed into 9,000 model-written ones) and `last` (the same 9,000 first, then the same 1,000, with a fresh learning-rate schedule). Same number of steps.
- **Training:** LoRA, rank 16, on the attention and feed-forward layers; AdamW, learning rate 2e-4, 5% warmup, linear decay, batch 16, one epoch. Set once, not tuned.
- **Writing:** greedy, at most 64 tokens.
- **Seed:** 1.

**Order:** Qwen, Llama, Gemma with `mix` and `last`, which take turns round by round. If time is left: `main` (no human data) for all three families, then seed 2.

**If the speed test, run before any training, says that five rounds do not fit before the hard stop,** all three families get four or three rounds instead.

**Hard stop: 3 January 2027, 22:00 in Dhaka.** If a family is not finished, we use the last round that both arms finished, if that is round 3 or later. Otherwise we report that it was not finished.

## Health check

After G0, before the loop. A family is stopped, and we say so, if more than 1% of its test summaries are empty, if more than 31% start with the same word (1.5 times the human share), or if its ROUGE-2 is below 10 (BART's G0 has 14.3).

## Planned tests

For each family, paired by article over the 5,000 test articles, 95% bootstrap interval. A test passes if the sign is as predicted and the interval excludes zero.

| | Claim | Test at G5 |
|---|---|---|
| **M1** | Copying grows although human data is mixed in | `mix`: `copy3` higher at G5 than at G1 |
| **M2** | Human data last stops it | `copy3`: `last` below `mix` |
| **M3** | Human data last is closer to human summaries | ROUGE-2: `last` above `mix` |
| **M4** | Human data last invents more | share of outputs with a number that is not in the article: `last` above `mix` |

**A claim "holds for the LLMs we tried" only if it passes in all three families.** Otherwise we name the families where it does and where it does not.

Then the two LLM judges rate 500 of the test articles per family (the first 500 of their English draw) with the same questions as before: human, G0, `mix` G5 and `last` G5. No claim is fixed for them. We report truth and quality for `last` against `mix`, whichever way they go.

Descriptive only: diversity, length, loss on human summaries, all rounds, `main`, seed 2, BERTScore, LaBSE.

## Limits known in advance

- **One seed per family.** The intervals cover the choice of test articles, not the luck of a training run. Three families cannot stand for all LLMs.
- Size is not the only change against BART: architecture, LoRA, one epoch instead of three, half the pool and greedy search instead of beam search differ too. A difference cannot be blamed on size alone.
- These models may have seen the BBC articles and their summaries before.

## Changes

None so far.
