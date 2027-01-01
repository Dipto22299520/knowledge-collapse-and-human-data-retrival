# Three LLMs: rules fixed before any of them was trained

Written 1 January 2027. All results of the small models were known, and so were the ratings of the two LLM judges ([../llm_judge/plan.md](../llm_judge/plan.md)). One change was made after the first training had finished: see [Changes](#changes).

**Question:** BanglaT5-small (60M) and BART-base (139M) are small. Does the same happen with models of 2 to 8 billion parameters, from three families? We look at **one round** of the loop, not at five.

## Setup

| Family | Model | Parameters |
|---|---|---|
| Llama | `meta-llama/Llama-3.1-8B` | 8.0B |
| Gemma | `google/gemma-4-E4B` | 7.9B |
| Qwen | `Qwen/Qwen3.5-2B-Base` | 2.3B |

All three are base models. All three get the same plain prompt, without a chat template.

- **Data:** the English study (XL-Sum): its 5,000 test articles, and the same 5,000 articles from each of its two pools of 20,000. Less data, so that three families fit into the time. The model reads the same text as BART: the first 512 BART tokens.
- **Three trainings per family, each from the original model:** G0 learns from 5,000 human summaries (pool A) and writes summaries for pool B. `mix` and `last` learn from those.
- **Arms:** `mix` (500 human summaries mixed into 4,500 model-written ones) and `last` (the same 4,500 first, then the same 500, with a fresh learning-rate schedule).
- **Training:** LoRA, rank 16, on the attention and feed-forward layers (in Qwen also on its linear attention); AdamW, learning rate 2e-4, 5% warmup, linear decay, batch 16, at most three epochs. Set once, not tuned.
- **When training stops:** a tenth of each training set is held out, the same articles in `mix` and `last`. The loss on them is measured twice per epoch. Training stops when it has not improved twice in a row, and the best weights are kept. In `last`, both parts stop on their own. No human summary outside the training set is used for this.
- **Writing:** greedy, at most 64 tokens.
- **Seed:** 1.

**Order:** Llama, Gemma, Qwen. In each family: G0, `mix`, `last`. If time is left: seed 2.

**Hard stop: 2 January 2027, 09:00 in Dhaka** (at first 3 January, 22:00; see [Changes](#changes)). A family that is not finished by then is reported as not finished.

## Health check

After G0, before the loop. A family is stopped, and we say so, if more than 1% of its test summaries are empty, if more than 31% start with the same word (1.5 times the human share), or if its ROUGE-2 is below 10 (BART's G0 has 14.3).

## Planned tests

For each family, paired by article over the 5,000 test articles, 95% bootstrap interval. A test passes if the sign is as predicted and the interval excludes zero.

| | Claim | Test |
|---|---|---|
| **M1** | One round is enough to copy more, although human data is mixed in | `copy3`: `mix` above G0 |
| **M2** | Human data last copies less than human data mixed in | `copy3`: `last` below `mix` |
| **M3** | Human data last invents more | share of outputs with a number that is not in the article: `last` above `mix` |

These are the three effects that BART already shows after one round (averages of three seeds): `copy3` 16.8 for G0, 21.8 for `mix`, 17.7 for `last`; outputs with a number that is not in the article 5.2% for `mix`, 7.6% for `last`. ROUGE-2 is not a planned test, because BART shows no difference after one round (13.3 and 13.4); its gap appears later.

**A claim "holds for the LLMs we tried" only if it passes in all three families.** Otherwise we name the families where it does and where it does not.

Then the two LLM judges rate 500 of the test articles per family (the first 500 of their English draw) with the same questions as before: human, G0, `mix` and `last`. No claim is fixed for them. We report truth and quality for `last` against `mix`, whichever way they go.

Descriptive only: ROUGE-2, diversity, length, loss on human summaries, steps until training stopped, seed 2, BERTScore, LaBSE.

## Limits known in advance

- **One round.** This shows whether the first step goes the same way in large models. It cannot show that things get worse round after round; only the small models show that.
- **One seed per family.** The intervals cover the choice of test articles, not the luck of a training run. Three families cannot stand for all LLMs.
- Size is not the only change against BART: architecture, LoRA, early stopping, a quarter of the pool and greedy search instead of beam search differ too. A difference cannot be blamed on size alone.
- Qwen is smaller than the other two (2.3B against 8B), and three of four of its layers use linear attention. If it behaves differently, we cannot say which of its differences is the reason.
- These models may have seen the BBC articles and their summaries before.

## Changes

**Night of 1 to 2 January 2027, before any of these models was trained:**

- Qwen 3.8 27B instead of Qwen3-8B-Base, to have a recent model. Qwen 4 35B (114 GB of weights) does not fit on our GPU with 96 GB. Llama stays at 3.1: Llama 3.3 exists only with 70 billion parameters, which is too slow for the time we have.
- Because Qwen is now more than three times as large: 5,000 articles per pool instead of 10,000, and Qwen comes last instead of first. The loss on human summaries is computed for 1,000 test articles.
- Three trainings per family instead of eleven: one round instead of five, to save GPU time. Early stopping with at most three epochs instead of one fixed epoch.
- The planned tests follow from that. "Copying grows from round 1 to round 5" became "copying grows from G0 to round 1". The ROUGE-2 test was dropped, because one round is too early for it in BART. The other two tests are the same, after round 1 instead of round 5.

**2 January 2027, about 03:30. Llama's G0 was trained and its scores were known, Llama's `mix` was being trained. No Gemma or Qwen model had been trained:**

- The computer has to be handed over on 2 January at 09:00. That is the new hard stop (before: 3 January, 22:00).
- Qwen 3.5 9B Base instead of Qwen 3.8 27B. After Llama and Gemma, the 27B model would need about five to seven more hours and could not finish by then. The 9B model is about as large as the other two, and it is a base model like them.
- If the speed test, run before Gemma is trained, says that the three trainings of the 9B model do not fit before 08:30, Qwen 3.5 2B Base (2.3B) is taken instead. Either way the model is chosen before any Qwen model is trained.
- Nothing else changes: data, settings, arms, order and planned tests stay as they are. The 5,000 articles per pool, chosen when Qwen was 27B, stay too.
- **04:05, after Llama's three trainings and before Gemma's first:** the speed test gave 3.4 to 5.9 hours for the three trainings of the 9B model (2.4 articles per second in training; its batches had to be split, because the GPU memory was full). After Gemma that does not fit before 08:30. So Qwen is Qwen 3.5 2B Base, as stated above. The speed test trains for 23 steps and saves nothing; no Qwen model had been trained.
