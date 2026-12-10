# Plan: does a Bangla summarizer collapse when it trains on its own summaries?

**Type:** 24-hour proof of concept (POC)
**Machine:** BRAC University PC, RTX 4080 Super (16 GB)
**Model:** `csebuetnlp/banglat5_small` (about 60M parameters), full fine-tuning
**Data:** https://www.kaggle.com/datasets/hasanmoni/bengali-text-summarization (about 80.3K article–summary pairs)

---

## 1. What we want to know

1. **Does it collapse?** Does quality fall when each new model trains on the previous model's summaries?
2. **What is lost, and where?** Rare words, numbers, variety? In the encoder or the decoder?
3. **How much human data fixes it?**

At the end we make one decision: **go, change the task, or stop** (section 9).

### One fix to the original idea

The first idea was: fine-tune once, generate summaries, compare them with the gold summaries. That gap is **not collapse**. It only shows that a 60M model is weaker than a human.

Collapse means quality keeps falling **round after round**. So we need a loop of at least 5 rounds.

---

## 2. The main design

### Data pools

Clean the data first (section 4). Then split once, with a fixed seed, and save the IDs.

| Pool | Size | Use |
|---|---|---|
| Test | 2,000 | Final scores only. Always human summaries. |
| Validation | 1,000 | Tune G0 once, then freeze all settings. |
| A | 20,000 | Training articles for even rounds |
| B | 20,000 | Training articles for odd rounds |
| C | 10,000 | Fresh human data for the repair test |
| Reserve | the rest | Do not touch in the POC |

### The chain

Every model starts **fresh from the original BanglaT5-small**, not from the previous model.

| Model | Trains on articles | Summaries come from |
|---|---|---|
| G0 | A | Humans |
| G1 | B | G0 |
| G2 | A | G1 |
| G3 | B | G2 |
| G4 | A | G3 |
| G5 | B | G4 |
| H_B | B | Humans (control) |

**Why two pools?** A model must not write summaries for articles it trained on. It may just repeat what it memorised. Switching between A and B avoids this.

**Why this is clean:** H_B, G1, G3 and G5 all train on the *same articles*. The only difference is how many times the summaries passed through a model: 0, 1, 3 and 5 times.

### Splitting the loss

This answers the question "what if the model was just bad from the start?"

| Loss | How to compute | Meaning |
|---|---|---|
| Starting gap | Human summaries vs H_B | The model never knew it |
| One-time loss | H_B − G1 | Harm from using model summaries once |
| **Loop loss** | **G1 − G5** | **This is collapse** |

Because every model starts fresh, we do not need a separate "fixed synthetic" arm. G1 already plays that role.

**Seeds:** 3 full chains (seeds 1, 2, 3). Same pools, different training seed.

---

## 3. Fixed settings

Tune these on G0 with validation data, once. Then freeze them for every run.

| Setting | Starting value |
|---|---|
| Text normalizer | `csebuetnlp/normalizer`, on all text, before tokenizing |
| Tokenizer | `use_fast=False` |
| Precision | `bf16`. Avoid `fp16`, because T5 can give NaN loss with it. |
| Max article length | 512 tokens |
| Max summary length | 95th percentile of gold summaries, rounded up |
| Batch size | 32 (lower it and use gradient accumulation if memory runs out) |
| Optimizer | AdamW, learning rate 5e-4, 5% warmup |
| Training length | 3 epochs = 1,875 steps at batch 32 |
| Label smoothing | 0 |
| Decoding | Beam 4, the same for making training summaries and for testing |

**Two rules that protect the result:**

- **Use the last checkpoint, always.** Do not pick the best checkpoint with human validation data. That would leak human signal into the synthetic rounds.
- **Do not filter the synthetic summaries.** Keep empty or broken ones, and count them. Filtering is a repair method, not part of the baseline.

---

## 4. Step 0: check the data (about 2 hours with setup)

We do not know how these summaries were made. One paper that used this dataset calls the summaries human-written. A public Bangla NLP list describes it as a mix of extractive and abstractive. Check before training.

**Automatic checks**

- [ ] Row count, column names, empty rows
- [ ] Exact duplicates and near-duplicates. Remove them **before** splitting.
- [ ] Article and summary length (median, 95th percentile)
- [ ] Share of articles cut at 512 tokens
- [ ] Share of `<unk>` tokens after normalizing
- [ ] **Copy rate:** share of summaries that appear word for word in the article
- [ ] Share of summaries that are just the first sentence
- [ ] Dataset licence (read it on the Kaggle page)

**Hand check**

- [ ] Read 50 random pairs. Mark each: good, copied, wrong, or broken.

**Gate 0**

- If more than half of the summaries are copied word for word, **stop and change the data**. The model will only learn to copy, and collapse will not show.
- Backup data: the Bengali part of XL-Sum (8,102 training pairs, written by BBC editors). It needs smaller pools.

---

## 5. Step 1: pilot and timing (about 1 hour)

1. Train G0 on 2,000 examples to test the whole pipeline.
2. Time three things: training on 20K, generating 20K, testing 2K.
3. Put the real times into the table below.

| Job | My guess | Real time |
|---|---|---|
| Train one model (20K, 3 epochs) | 15 min | |
| Generate 20K summaries, beam 4 | 8 min | |
| Generate and score 2K test items | 2 min | |

These are guesses, not measurements. If the real times are 1.5x slower, the required plan takes about 26 hours, so use the cut list in section 8.

**Gate 1**

G0 must beat both of these on ROUGE-2:

- the first sentence of the article (lead-1)
- BanglaT5-small with no fine-tuning

If it fails, train longer or fix the data. Do not start the loop with a weak G0.

---

## 6. Step 2: run the loop

Run **seed 1 first**, all the way: G0 to G5, plus H_B. This is about 2.5 hours. Look at the numbers. Then run seeds 2 and 3.

For every round, save:

- the model
- all generated summaries (training pool and test set)
- every score, per article, not only the average
- the config and the seed

---

## 7. What to measure

Score all models on the **same 2,000 test articles** against **human** summaries.

### Main metrics (choose now, do not change later)

1. **ROUGE-2 F1:** overall quality.
2. **Rare-word recall:** of the rare words in the gold summary, how many does the model produce? This shows tail loss.

Set word groups from the human summaries in pools A and B: common, medium and rare. Fix the cut-offs before looking at any result.

### Supporting metrics

| What | Metric |
|---|---|
| Quality | ROUGE-1, ROUGE-L |
| Meaning | BERTScore F1 and LaBSE cosine similarity |
| Facts | Number accuracy: share of numbers in the summary that are in the article. Handle Bangla and English digits. |
| Variety | Distinct-2, vocabulary size, share of summaries with the same first 3 words |
| Copying | Share of summary 3-grams copied from the article |
| Hidden knowledge | Model loss on **gold** summaries, split by common / medium / rare words |
| Health | Average length, empty outputs, repeated phrases |

**Warning on ROUGE:** Google's default `rouge_score` tokenizer removes Bangla letters, so scores come out near zero. Use the csebuetnlp version with Bengali support: https://github.com/csebuetnlp/xl-sum/tree/master/multilingual_rouge_scoring

**Warning on BERTScore:** it often stays high even when facts are wrong. Never use it alone.

### LLM judge: one judge is enough for the POC

- Use an API judge, so the GPU stays free. Record the exact model version.
- 200 test articles × 3 systems (H_B, G1, G5) = 600 outputs.
- Score 1 to 5 on three things: **faithful** (no wrong facts), **complete** (main point is there), **fluent**.
- Hide the system names. Shuffle the order.
- Save every raw judge answer.
- **Human check:** two people score 50 of the same outputs without seeing the judge's scores. If the judge and humans disagree a lot, do not report the judge.

Use 3 judges later, in the full paper.

---

## 8. Finding where it breaks, and fixing it

### 8a. Where in the output?

Compare H_B, G1, G3 and G5 by:

- word group (common, medium, rare)
- news category (the dataset has a `category` column)
- article length (short, medium, long)
- numbers vs normal words

### 8b. Where in the model?

This needs no training. Take G5 and replace **one part** with the same part from G1:

1. encoder
2. decoder
3. shared embeddings and output layer

If replacing the decoder brings the score back, most of the damage is in the decoder.

**Control:** also swap parts between two G1 models from different seeds. Swapping alone can hurt a model. Only trust effects larger than this.

### 8c. Cure: repair a collapsed model

Fine-tune with *n* fresh human pairs from pool C, where *n* = 500, 2,000, 4,000. Do it from two starting points:

- G5 (collapsed)
- original BanglaT5-small (never collapsed)

Use the same number of steps for both.

**This control matters most.** If both reach the same score, we did not "repair" anything. The model simply learned again from human data.

### 8d. Prevention: mix in human data each round

Run the loop again, but in every round replace some synthetic summaries with the human ones:

- 10% human (2,000 of 20,000)
- 20% human (4,000 of 20,000)

Use one seed in the POC. This gives a direction, not a proof. Compare with the "original model + 2,000" and "+ 4,000" runs from 8c. If they score the same, the synthetic data added nothing.

### 8e. Optional: is it only beam search?

Run one chain with sampling (top-p 0.95) in place of beam 4. If collapse only happens with beam search, the cause is decoding, not training.

### Time budget

| Work | Guess |
|---|---|
| Setup and data check | 2 h |
| Pilot | 1 h |
| Main chain, 3 seeds | 6.5 h |
| H_B control, 3 seeds | 0.75 h |
| Testing all models | 1.6 h |
| Part swaps | 0.6 h |
| Cure (18 short runs) | 0.9 h |
| Prevention (2 chains) | 3.6 h |
| Judge, plots, reading results | 2.5 h |
| **Total required** | **about 19.5 h** |
| Optional sampling chain | 2.1 h |

**If time is short, cut in this order:** sampling chain → 20% prevention → cure at 500 → part swaps.
**Never cut:** 3 seeds, H_B, the data check.

---

## 9. Decision rules (written before we see results)

**Collapse is real if:** a main metric gets worse from G1 to G5 in **all 3 seeds**, the average drop is more than **2× the spread between seeds**, and the 95% bootstrap interval over test articles does not include zero.

| What we see | What it means | Next step |
|---|---|---|
| ROUGE-2 and rare words both drop | Clear collapse | Go |
| ROUGE-2 flat, rare words or numbers drop | **Hidden collapse.** Normal scores miss the damage. | Go. This is the strongest story. |
| Drop from H_B to G1, then flat | One-time loss, not collapse | Change the task |
| Nothing drops | No collapse here | Change the task or stop |

**Be ready for a weak effect.** The articles stay human in every round. Only the summaries are synthetic, so the real article keeps pulling the model back. Earlier work in English also found bigger diversity loss on more creative tasks.

**Backup task, same data and code:** give the model the summary and ask it to write the start of the article. This task is much more open, so collapse should be easier to see.

---

## 10. Is it new enough?

**Already done. Do not claim these:**

- Guo et al., "The Curious Decline of Linguistic Diversity" (NAACL 2024 Findings, arXiv 2311.09807). They ran 6 rounds of recursive fine-tuning on **English news summarization**, with a fresh base model each round. This is very close to our loop. **Read it first.**
- "Model Collapse in Bangla and English" (Gemma-3-270m, 2026). Its release page does not mention summarization or a human-data sweep. Check the paper.
- "Languages Collapse Unevenly" (2026). It includes Bengali. We have only seen the abstract. Check the paper.

**What could be ours:**

1. Splitting the loss into *never knew it*, *one-time loss* and *loop loss*.
2. Showing **where** it breaks: rare words, numbers, encoder or decoder.
3. The repair test **with the fresh-model control**.
4. Testing *which* human examples repair best: random ones, or ones with rare words and numbers. (After the POC.)

"First collapse study in Bangla" is not a safe claim.

---

## 11. Output files

```
collapse-poc/
  plan.md
  config.yaml            # all frozen settings
  data/splits/           # article IDs for each pool
  data/audit.md          # results of section 4
  runs/seed1/G0 ... G5, H_B/
  runs/cure/  runs/prevent/  runs/swap/
  outputs/               # every generated summary
  judge/raw/             # every raw judge answer
  results/per_article.csv
  results/summary.csv
  report.md              # final decision
```

Columns of `per_article.csv`:
`run, seed, round, article_id, category, metric, value`

**Back up `outputs/`, `judge/` and `results/` off the university PC after each seed.**

### Plots to make

1. ROUGE-2 and rare-word recall by round (G0 to G5), with all 3 seeds
2. Loss split: starting gap, one-time loss, loop loss
3. Recall by word group, by round
4. Cure: score vs number of human pairs, from G5 and from the original model

---

## 12. Rules for the coding agent

1. Build in this order: data check → metrics → training → generation → loop → repair.
2. Test the metrics first. Gold vs gold must give ROUGE = 1.0. Gold vs shuffled gold must be low.
3. Stop at Gate 0 and Gate 1 and report. Do not continue on your own.
4. Every job must be able to resume after a crash.
5. Never overwrite a finished run.
6. Never train on test articles. Add a check that fails if any test ID is in a training pool.
7. Do not change the main metrics or decision rules after seeing results.
8. Log the real time of every job.

---

## 13. Checklist

- [ ] Setup, download, data check
- [ ] **Gate 0:** data is good enough
- [ ] Metrics tested
- [ ] Pilot done, real times written in
- [ ] **Gate 1:** G0 beats lead-1 and the untuned model
- [ ] Seed 1: G0–G5 and H_B
- [ ] Quick look at seed 1
- [ ] Seeds 2 and 3
- [ ] Part swaps
- [ ] Cure runs
- [ ] Prevention runs
- [ ] Judge and 50-item human check
- [ ] Plots and `report.md`
- [ ] **Decision:** go, change the task, or stop

---

## 14. If the answer is "go"

One 60M model on one dataset is not enough for ACL. Add:

- a bigger BanglaT5 and one decoder-only model
- a second dataset (XL-Sum Bengali) and one more language
- 3 seeds for prevention, with more human shares (5, 10, 20, 50%)
- 3 LLM judges and a larger human evaluation
- targeted vs random human repair data

ARR deadline for ACL 2027: **4 January 2027**.