# Three LLMs: rules fixed before any of them was trained

Written 1 January 2027. All results of the small models were known, and so were the ratings of the two LLM judges ([../llm_judge/plan.md](../llm_judge/plan.md)).

**Question:** BanglaT5-small (60M) and BART-base (139M) are small. Does the same happen with models of 8 to 27 billion parameters, from three families?

## Setup

| Family | Model | Parameters |
|---|---|---|
| Llama | `meta-llama/Llama-3.1-8B` | 8.0B |
| Gemma | `google/gemma-4-E4B` | 7.9B |
| Qwen | `Qwen/Qwen3.8-27B` | 27.8B |

Llama and Gemma are base models. Qwen 3.8 is not published as a base model, so we take the published one, which was also trained to follow instructions. All three get the same plain prompt, without a chat template.

- **Data:** the English study (XL-Sum): the same 3,000 of its 5,000 test articles, and the same 5,000 articles from each of its two pools of 20,000. Less data, so that three families fit into the time. The model reads the same text as BART: the first 512 BART tokens.
- **Loop:** G0 learns from 5,000 human summaries. Then five rounds. The pools take turns. Every round starts again from the original model.
- **Arms:** `mix` (500 human summaries mixed into 4,500 model-written ones) and `last` (the same 4,500 first, then the same 500, with a fresh learning-rate schedule). Same number of steps.
- **Training:** LoRA, rank 16, on the attention and feed-forward layers (in Qwen also on its linear attention); AdamW, learning rate 2e-4, 5% warmup, linear decay, batch 16, one epoch. Set once, not tuned.
- **Writing:** greedy, at most 64 tokens.
- **Seed:** 1.

**Order:** Llama, Gemma, Qwen (the slowest last) with `mix` and `last`, which take turns round by round. If time is left: `main` (no human data) for all three families, then seed 2.

**If the speed test, run before any training, says that three rounds of Qwen do not fit before the hard stop after five rounds of the other two,** Llama and Gemma get four or three rounds instead.

**Hard stop: 3 January 2027, 22:00 in Dhaka.** If a family is not finished, we use the last round that both arms finished, if that is round 3 or later. Otherwise we report that it was not finished.

## Health check

After G0, before the loop. A family is stopped, and we say so, if more than 1% of its test summaries are empty, if more than 31% start with the same word (1.5 times the human share), or if its ROUGE-2 is below 10 (BART's G0 has 14.3).

## Planned tests

For each family, paired by article over the 3,000 test articles, 95% bootstrap interval. A test passes if the sign is as predicted and the interval excludes zero.

| | Claim | Test at G5 |
|---|---|---|
| **M1** | Copying grows although human data is mixed in | `mix`: `copy3` higher at G5 than at G1 |
| **M2** | Human data last stops it | `copy3`: `last` below `mix` |
| **M3** | Human data last is closer to human summaries | ROUGE-2: `last` above `mix` |
| **M4** | Human data last invents more | share of outputs with a number that is not in the article: `last` above `mix` |

**A claim "holds for the LLMs we tried" only if it passes in all three families.** Otherwise we name the families where it does and where it does not.

Then the two LLM judges rate 500 of the test articles per family (the first 500 of their English draw that are among the 3,000) with the same questions as before: human, G0, `mix` G5 and `last` G5. No claim is fixed for them. We report truth and quality for `last` against `mix`, whichever way they go.

Descriptive only: diversity, length, loss on human summaries, all rounds, `main`, seed 2, BERTScore, LaBSE.

## Limits known in advance

- **One seed per family.** The intervals cover the choice of test articles, not the luck of a training run. Three families cannot stand for all LLMs.
- Size is not the only change against BART: architecture, LoRA, one epoch instead of three, a quarter of the pool and greedy search instead of beam search differ too. A difference cannot be blamed on size alone.
- Qwen is larger than the other two and was trained to follow instructions. If it behaves differently, we cannot say which of its differences is the reason.
- These models may have seen the BBC articles and their summaries before.

## Changes

**Night of 1 to 2 January 2027, before any of these models was trained:**

- Qwen 3.8 27B instead of Qwen3-8B-Base, to have a recent model. Qwen 4 35B (114 GB of weights) does not fit on our GPU with 96 GB. Llama stays at 3.1: Llama 3.3 exists only with 70 billion parameters, which is too slow for the time we have.
- Because Qwen is now more than three times as large: 5,000 articles per pool instead of 10,000, 3,000 test articles instead of 5,000, and Qwen comes last instead of first. The loss on human summaries is computed for 1,000 test articles.
- The planned tests are the same.
