# Bigger model: plan fixed before any result

Written 29 December 2026, before sarvam-1 was trained on anything here. Earlier work with it measured only speed and memory.

## Question

Does a larger, decoder-only model also copy more each round, and does the ruler reduce that? All other results come from BanglaT5-small (60M parameters).

## Setup

- **Model:** sarvam-1 (2.5B parameters, a base model with Bengali support), LoRA rank 16 on all attention and MLP layers. Each round starts again from the original model.
- **Data:** XL-Sum Bengali, with the pools, test set and 325 human pairs per round of [fix_plan.md](fix_plan.md).
- **Training:** 3 epochs, learning rate 2e-4, batch 16. Set once, not tuned.
- **Input:** the first 768 tokens of the article, about the same text as BanglaT5's 512. Summaries up to 80 tokens.
- **Size:** seed 1 only, 3 rounds. On BanglaT5-small, copying had already risen from 32% to 62% by round 3.
- **Arms:** `mix` (beam-search summaries + 10% human) and `ruler` (16 samples, same choice rule and constants + 10% human). They take turns, so if time runs out they are compared at the last round both finished.

## Step 1: health check

G0 is trained on human summaries and tested. **If more than 35% of its test summaries open with a form of "বাংলাদেশ", the loop is not run.** That is 1.5 times the human share (23%); BanglaT5-small reached 91%. I also read outputs before the loop starts.

## Step 2: the loop

- **If the ruler passes its test on headlines** ([../fix_plan.md](../fix_plan.md)): run `mix` and `ruler`.
- **If it fails there:** run `mix` only, to test whether the problem carries over.
- **Hard stop on 1 January 2027,** whatever is finished.

## How it will be read

| Comparison, 1,012 test articles | Same pattern if |
|---|---|
| `mix` at the last round against G0 | `copy3` is higher and the 95% paired bootstrap interval excludes zero |
| `ruler` against `mix`, same round | `copy3` is lower with an interval below zero, and the ROUGE-2 interval is not entirely below zero |

**One seed cannot carry a claim on its own.** It allows "we saw the same pattern in one run of a 2.5B model", not "this holds for large models". A result in the other direction is reported just the same.

## Limits known in advance

- Model size, architecture, LoRA, epochs and tokenizer all differ from BanglaT5-small, so a difference cannot be blamed on size alone.
- sarvam-1 may have seen these BBC articles in pretraining.
- Likelihood of the human summaries is not measured here.

## Changes

None since the first training run.
