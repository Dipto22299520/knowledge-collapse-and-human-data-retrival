# Report: does a Bangla summarizer collapse when it trains on its own summaries?

**Status:** draft, updated 25 December 2026 with the XL-Sum Bengali replication (section 9). Sections 1–8 cover the headline study: the main loop (3 seeds) and every section 8 experiment.
**Still pending:** the LLM judge with the 50-item human check, and the Step 0 hand check and licence.

Plan: [plan.md](plan.md). Settings: [config.yaml](config.yaml). All numbers: [results/summary.csv](results/summary.csv) and [results/report_numbers.json](results/report_numbers.json). Figures are rebuilt with `python src/report.py`. XL-Sum has its own [plan](xlsum/plan.md), [settings](xlsum/config.yaml) and [results](xlsum/results/summary.csv).

---

## Decision

**Recommendation: go, with a changed story: collapse through extractive drift.** It was found in the headline study and then confirmed on XL-Sum Bengali, with hypotheses and rules fixed before any model was trained on that data.

| G1 → G5, mean of 3 seeds | Headlines | XL-Sum | Rule met on XL-Sum |
|---|---|---|---|
| ROUGE-2 | −2.33 (−9%) | −1.76 (−22%) | **yes (H1)** |
| Summary 3-grams copied from the article | +8.8 points | +24.8 points | **yes (H2)** |

In the headline study:

- **Collapse on ROUGE-2 is clear.** It meets all three conditions of the collapse rule in plan section 9. ROUGE-2 falls from G1 to G5 in all 3 seeds, by 2.33 points on average. The spread between seeds is only 0.29 points (8× smaller), and the 95% bootstrap interval excludes zero in every seed.
- **There is no reliable evidence of rare-word loss.** Rare-word recall, the second main metric, falls in seeds 1 and 2 but rises in seed 3, and every interval includes zero. It fails the decision rule. The intervals are wide (down to −3.2 points), so a small loss cannot be ruled out. XL-Sum differs here: rare-word recall does fall, but about as much as medium-word recall (section 9).
- **What is lost instead:** each round the model copies more from the article and writes longer headlines. Its likelihood of the human headlines also collapses (section 4).

The decision table in plan section 9 has no row for "ROUGE-2 drops, rare words flat". The nearest row is "clear collapse", but the tail-loss story that row assumed is not what we see.

The two conditions set for "go":

1. **Change the story.** The new story is **extractive drift plus hidden-knowledge loss**, not tail loss. It was found *after* seeing the headline results, so the paper must call the headline study exploratory for it. Extractive drift was then tested as a fixed hypothesis on XL-Sum; hidden-knowledge loss was only a secondary measure there.
2. **Replicate on XL-Sum Bengali: done.** The Kaggle "summaries" are newspaper headlines (median 7 words), so a dataset with real summaries was needed. Both hypotheses are confirmed there (section 9).

---

## 1. What ran

| | |
|---|---|
| Model | `csebuetnlp/banglat5_small`, full fine-tuning, bf16, every model from the original checkpoint |
| Data | 79,945 clean pairs (Kaggle, Prothom Alo). Gate 0 passed: verbatim copy rate 2.15%. |
| Pools | test 2,000 · val 1,000 · A 20,000 · B 20,000 · C 10,000 |
| Training | 3 epochs, batch 32, lr 5e-4, **last checkpoint always** (`best/` saved but not used) |
| Decoding | beam 4 for training summaries and for test |
| Runs | G0–G5 + H_B × 3 seeds, baselines, part swaps, 18 cure runs, 2 prevention chains, 1 sampling chain |
| Real compute | 5.8 GPU hours in total (plan estimate: 19.5 h) |

**Gate 1 passed.** G0 ROUGE-2 is 25.37, against 14.47 for lead-1 and 13.64 for the untuned model.

---

## 2. Does it collapse? (plan section 9)

![ROUGE-2 and rare-word recall by round](results/plots/fig1_by_round.png)

| Main metric | G1 → G5, seed 1 / 2 / 3 | Mean | Spread (max − min) | Worse in all 3 seeds | Drop > 2× spread | 95% CI excludes 0 |
|---|---|---|---|---|---|---|
| **ROUGE-2** | −2.47 / −2.35 / −2.18 | **−2.33** | 0.29 | **yes** | **yes (8×)** | **yes, all 3 seeds** |
| **Rare-word recall** | −1.42 / −1.45 / +0.32 | −0.85 | 1.77 | **no** | **no** | **no, in any seed** |

Paired bootstrap over test articles, G5 − G1, 95% interval ([results/bootstrap.csv](results/bootstrap.csv)):

| Metric | Seed 1 | Seed 2 | Seed 3 |
|---|---|---|---|
| ROUGE-2 | −2.47 [−3.23, −1.72] | −2.35 [−3.10, −1.62] | −2.18 [−2.98, −1.42] |
| Rare-word recall | −1.42 [−3.21, +0.43] | −1.44 [−3.22, +0.21] | +0.32 [−1.33, +2.05] |

Rare-word recall uses the 1,292 test articles whose human headline has a rare word. ROUGE-1, ROUGE-L, LaBSE and BERTScore also exclude zero in every seed.

Every supporting quality metric also falls in all 3 seeds:

| Metric (mean of 3 seeds) | H_B | G0 | G1 | G3 | G5 | G5 − G1 |
|---|---|---|---|---|---|---|
| ROUGE-1 | 42.05 | 42.20 | 41.84 | 40.17 | 39.11 | −2.73 |
| ROUGE-2 | 25.26 | 25.24 | 24.99 | 23.66 | 22.65 | −2.33 |
| ROUGE-L | 40.39 | 40.53 | 40.18 | 38.56 | 37.49 | −2.69 |
| LaBSE cosine | 67.24 | 67.38 | 66.97 | 65.62 | 64.72 | −2.25 |
| BERTScore F1 | 80.52 | 80.52 | 80.38 | 79.79 | 79.40 | −0.98 |
| Rare-word recall | 34.26 | 34.05 | 34.93 | 34.17 | 34.08 | −0.85 |

The drop is about 9% of ROUGE-2 over 5 rounds. That is a real effect, but a moderate one. The model has not fallen apart: outputs are not empty (at most 0.05%) and there is almost no repetition. Plan section 9 warned of a weak effect, because the articles stay human in every round.

---

## 3. Splitting the loss

![One-time loss vs loop loss](results/plots/fig2_loss_split.png)

| Part | ROUGE-2 | NLL of human summaries (nats/token) |
|---|---|---|
| Starting gap: H_B's level | 25.26 (ceiling unknown) | 1.80 |
| One-time loss, H_B → G1 | **0.28** (one seed goes the other way: −0.39 / +0.08 / −0.52) | **0.97** |
| Loop loss, G1 → G5 | **2.33** | **1.28** |

- **ROUGE-2 says the loop does almost all the damage.** The one-time loss cannot be told apart from zero: its interval includes zero in every seed.
- **Likelihood tells a different story.** A single round of synthetic data already makes the model much less likely to produce the human headline: 1.80 → 2.77 nats/token. Its top beam output barely changes, but the distribution behind it moves. ROUGE does not see this.

---

## 4. What is lost (8a)

### Word groups: common words fall most, not rare ones

![Recall by word group](results/plots/fig3_word_groups.png)

Change in recall, G1 → G5 (mean of 3 seeds):

| Group | Change |
|---|---|
| Rare | −0.85 (not consistent across seeds) |
| Medium | −0.92 (all seeds; interval excludes zero only in seed 2) |
| Common | −1.65 (all seeds; interval excludes zero in every seed) |

This does not support the tail-loss hypothesis. Only the common group falls reliably. The groups were not tested against each other, so their ranking is descriptive. Number recall falls by 1.69 on average, but its interval includes zero in every seed (465 articles), so it is not a reliable loss. The share of numbers in the summary that appear in the article rises slightly, which fits more copying.

### The model drifts toward the article

![Copying and length by round](results/plots/fig5_drift.png)

| Mean of 3 seeds | Human summaries | H_B | G1 | G5 |
|---|---|---|---|---|
| Summary 3-grams copied from the article | 23.7% | 46.3% | 50.8% | **59.6%** |
| Length, words | 7.66 | 7.85 | 8.04 | **8.68** |
| Vocabulary size (2,000 outputs) | — | 5,783 | 5,959 | 6,276 |
| Distinct-2 | — | 88.1 | 88.1 | 88.2 |
| Share with a shared first 3 words | — | 2.6% | 3.0% | 3.5% |

This is the clearest signal in the study. From G1 to G5, copying rises by 9.9 / 8.1 / 8.4 points and length by 0.76 / 0.59 / 0.55 words (seeds 1 / 2 / 3), and every bootstrap interval excludes zero. Every round makes the outputs more extractive and longer, in every seed, and moves them further from human headline style. The model was already more extractive than humans (46% vs 24%), and **the loop amplifies the model's own bias.**

**There is no diversity loss.** Distinct-2 is flat and vocabulary *grows*, because copying pulls in more article words. This differs from Guo et al. (2024), who found falling diversity on English news summaries. A likely reason: our input articles stay human and anchor the vocabulary.

### Hidden knowledge: likelihood of human summaries collapses

![Loss on human summaries by word group](results/plots/fig6_hidden_knowledge.png)

- **NLL per word rises steeply in every group, H_B → G5:** rare 1.66 → 3.60, medium 2.55 → 5.72, common 1.82 → 4.29.
- **Rare words have the lowest loss.** A likely reason is that rare words in headlines are mostly names copied from the article, which the encoder makes easy. This is a guess, not checked.
- **This is the largest relative change in the study:** NLL more than doubles while ROUGE-2 falls 9%.

### By article length and news category

ROUGE-2, mean of 3 seeds. These subgroups have no intervals, so read them as descriptive.

| Article length | Articles | G1 | G5 | Change | Relative |
|---|---|---|---|---|---|
| Short | 672 | 33.42 | 30.80 | −2.62 | −8% |
| Medium | 668 | 25.11 | 22.58 | −2.53 | −10% |
| Long | 660 | 16.27 | 14.42 | −1.84 | −11% |

| Category | Articles | G1 | G5 | Change |
|---|---|---|---|---|
| bangladesh | 1,453 | 26.71 | 24.62 | −2.09 |
| international | 133 | 22.26 | 19.53 | −2.73 |
| economy | 109 | 30.75 | 27.86 | −2.90 |
| sports | 95 | 7.58 | 7.82 | +0.24 |
| entertainment | 60 | 19.52 | 13.78 | −5.74 |
| other | 150 | 19.67 | 15.50 | −4.17 |

- **The loss appears at every article length.** It is not only a long-article problem.
- **Entertainment falls most, but it has only 60 articles.** Do not build a claim on it.
- **Sports does not fall, but it starts very low** (7.58), so there is little left to lose.

---

## 5. Where in the model (8b)

![Part swaps](results/plots/fig8_swap.png)

Change in ROUGE-2 when one part of G5 is replaced with the same part from G1 (same seed). The control swaps the same part between G1 models of different seeds.

| Part from G1 | Gain (seeds 1 / 2 / 3) | Mean | Control (mean) | Copy share of the result, seed 1 |
|---|---|---|---|---|
| Encoder | +1.31 / +0.93 / +0.76 | **+1.00** | −0.10 | 54.5% (G5: 60.4%) |
| Decoder | +0.61 / +0.93 / +0.70 | **+0.75** | −0.24 | 59.8% |
| Embeddings + output layer | +0.06 / 0.00 / −0.01 | +0.02 | −0.07 | 60.3% |

- **Damage is split between the encoder and the decoder.** Neither alone brings the score back: +1.00 and +0.75 against a 2.33 loss. All gains are larger than the largest control effect (|0.41|).
- **The embeddings carry no damage.**
- **The extractive drift sits mostly in the encoder.** An encoder swap cuts copying by about 6 points in every seed (54.5 / 53.6 / 53.4 vs 60.4 / 59.3 / 59.2). A decoder swap barely changes it. This was not predicted. It is worth a targeted follow-up, for example probing the encoder states.

---

## 6. Repair with fresh human data (8c)

![Cure](results/plots/fig4_cure.png)

Fine-tuning on *n* human pairs from pool C. Both starting points get the same number of steps. Mean of 3 seeds:

| n | From G5 | From original | G5 start ahead by | Share of loop loss recovered | NLL from G5 / from original |
|---|---|---|---|---|---|
| 0 | 22.65 | — | — | 0% | 4.04 / — |
| 500 | 22.87 | 21.47 | +1.40 | 9% | 2.19 / 4.00 |
| 2,000 | 23.65 | 21.96 | +1.69 | 43% | 2.03 / 3.09 |
| 4,000 | 23.89 | 22.56 | +1.33 | 53% | 1.97 / 2.52 |

- **The control passes.** Starting from G5 beats starting fresh at every *n*, in every seed. So the collapsed model still holds useful task knowledge, and the human data really repairs it rather than retraining from zero.
- **Repair is partial.** Even 4,000 pairs recover only half the loop loss, and no run reaches G1 (24.99).
- **Likelihood recovers almost at once.** 500 pairs take NLL from 4.04 to 2.19, already better than G1's 2.77. So the hidden-knowledge damage is shallow and cheap to fix. The damage to what the model actually generates is deeper.

---

## 7. Prevention: mix human data into every round (8d, seed 1 only)

![Variants, seed 1](results/plots/fig7_variants_seed1.png)

| Chain (seed 1) | G1 | G5 | Loop loss | G5 NLL |
|---|---|---|---|---|
| Main (0% human) | 25.02 | 22.55 | 2.47 | 4.07 |
| 10% human per round | 25.01 | 23.43 | 1.59 | 2.85 |
| 20% human per round | 25.30 | 23.61 | 1.69 | 2.51 |
| Original + 4,000 human only (cure) | — | 22.55 | — | 2.52 |

- **Mixing slows collapse in ROUGE-2 by about a third but does not stop it.**
- **20% is not clearly better than 10% on ROUGE-2.** The difference is within the noise expected from one seed.
- **Mixing protects likelihood strongly:** NLL 2.85 and 2.51 against 4.07.
- **The synthetic data still adds value.** The mixing subset is drawn with the same seed every round, so the 10% chain saw 4,000 distinct human pairs in total and the 20% chain 8,000. The 10% chain beats "original + 4,000 human" by 0.9 ROUGE-2.
- **Missing comparison:** there is no "original + 8,000" run for the 20% chain.
- **This is one seed only:** a direction, not a proof.

---

## 8. Is it only beam search? (8e, seed 1 only)

With top-p 0.95 sampling for the training summaries (test decoding stays beam 4):

- **Sampled summaries start worse:** G1 = 24.03, against 25.02 with beam.
- **The loop loss is the same:** 2.40 vs 2.47 for beam. **Collapse is not caused by beam search.**
- **Sampling keeps the distribution closer to human:** G5 NLL is 3.26 vs 4.07. It ends lower on ROUGE-2 (21.63), with the longest outputs (9.1 words) and the largest vocabulary.

---

## 9. Replication on XL-Sum Bengali

**Both hypotheses are confirmed.** [The plan](xlsum/plan.md) fixed the hypotheses and the rule before any model was trained on this data. Each hypothesis needed the predicted sign in all 3 seeds, a mean change of more than 2× the seed spread, and a 95% bootstrap interval that excludes zero in every seed.

### Setup

The loop, code and metrics are the same as in the headline study. These things differ:

| | Headlines | XL-Sum |
|---|---|---|
| Clean pairs | 79,945 | 10,124 |
| Human summary, median length | 7 words | 22 words |
| Pools A / B / C | 20,000 / 20,000 / 10,000 | 3,250 / 3,250 / 1,600 |
| Test articles | 2,000 | 1,012 (official set) |
| Articles cut at 512 tokens | 20% | 67% |
| Epochs | 3 | 10 (chosen from 3, 6, 10, 15 on G0 validation ROUGE-2, then frozen) |

**Gate 1 passed.** G0 (seed 1) ROUGE-2 is 8.45, against 5.71 for lead-1 and 3.24 for the untuned model. The whole replication took 2.9 GPU hours. Prevention and sampling were not run on XL-Sum.

### The planned test

![ROUGE-2 and rare-word recall by round, XL-Sum](xlsum/results/plots/fig1_by_round.png)

| Hypothesis, G1 → G5 | Seed 1 | Seed 2 | Seed 3 | Mean | Spread | Verdict |
|---|---|---|---|---|---|---|
| **H1:** ROUGE-2 falls | −2.09 [−2.66, −1.54] | −1.39 [−1.93, −0.86] | −1.80 [−2.39, −1.19] | **−1.76** | 0.70 (2.5×) | **confirmed** |
| **H2:** copied 3-grams rise | +26.0 [24.6, 27.5] | +24.3 [22.7, 25.8] | +23.9 [22.3, 25.6] | **+24.8** | 2.10 (11.8×) | **confirmed** |

H2 passes easily. H1 passes the seed-spread condition by a smaller margin (2.5× against the required 2×). All intervals: [xlsum/results/bootstrap.csv](xlsum/results/bootstrap.csv).

![Copying and length by round, XL-Sum](xlsum/results/plots/fig5_drift.png)

| Mean of 3 seeds | Human summaries | H_B | G0 | G1 | G3 | G5 | G5 − G1 |
|---|---|---|---|---|---|---|---|
| ROUGE-2 | — | 7.83 | 8.22 | 7.94 | 6.81 | 6.17 | −1.76 |
| ROUGE-L | — | 17.33 | 17.79 | 17.21 | 15.35 | 14.33 | −2.88 |
| LaBSE cosine | — | 61.29 | 61.82 | 60.47 | 58.25 | 56.86 | −3.60 |
| Copied 3-grams (%) | 8.7 | 32.3 | 32.7 | 46.0 | 62.2 | **70.7** | +24.8 |
| Length, words | 21.8 | 16.8 | 16.8 | 16.2 | 16.7 | 17.3 | +1.1 |
| NLL of human summaries | — | 3.13 | 3.14 | 5.06 | 6.28 | 6.95 | +1.89 |

- **G5 is only just above the lead-1 baseline:** 6.17 against 5.71 ROUGE-2.
- **Copying starts in the first synthetic round.** G1 copies 12 to 15 points more than H_B, and every interval excludes zero. ROUGE-2 shows no clear change in that round (+0.15 / −0.02 / +0.18).

### Secondary results

These were not part of the planned test, so read them as descriptive.

**Word recall falls in all three groups.** From G1 to G5, rare words lose 2.64 points, medium 2.59 and common 2.08. Every interval excludes zero in every seed. Rare-word loss is therefore visible here, unlike on headlines. But medium words fall by almost the same amount, so this is a general loss, not a loss that starts with rare words.

**Diversity gives a mixed picture.** Distinct-2 rises (79.4 → 82.7) and vocabulary grows (5,228 → 5,811), as copying would predict. But the share of summaries whose first 3 words also open another summary rises from 38% to 49%, against 36% for H_B. On headlines it stayed near 3%.

**The damage sits mainly in the encoder.**

![Part swaps, XL-Sum](xlsum/results/plots/fig8_swap.png)

| Part from G1 put into G5 | ROUGE-2 gain (seeds 1 / 2 / 3) | Mean | Copied 3-grams (G5: 70.7%) |
|---|---|---|---|
| Encoder | +1.28 / +0.82 / +1.02 | **+1.04** | **51.9%** |
| Decoder | +0.05 / +0.29 / +0.13 | +0.16 | 71.8% |
| Embeddings + output layer | +0.03 / +0.03 / +0.05 | +0.04 | 70.8% |

The encoder swap recovers 59% of the ROUGE-2 loss. The mean decoder gain is smaller than the largest control effect (|0.23|), so it cannot be told apart from noise. On headlines the decoder also mattered. In both datasets the copying drift follows the encoder.

**Repair is quick, but the case for reusing the collapsed model is weaker.**

![Repair, XL-Sum](xlsum/results/plots/fig4_cure.png)

| Human pairs | ROUGE-2 from G5 | From original | G5 start ahead by | Copied 3-grams from G5 | NLL from G5 / from original |
|---|---|---|---|---|---|
| 0 | 6.17 | — | — | 70.7% | 6.95 / — |
| 500 | 7.04 | 6.54 | +0.51 | 36.3% | 3.42 / 3.64 |
| 1,500 | 7.33 | 7.28 | +0.05 | 34.0% | 3.26 / 3.26 |

- **500 human pairs undo most of the copying** (70.7% → 36.3%) and recover 49% of the ROUGE-2 loop loss. 1,500 pairs recover 65%.
- **At 1,500 pairs the two starting points are level.** So at that size we cannot say the human data repairs G5 rather than simply retraining it. On headlines the G5 start stayed ahead at every size.

### Limits

- **The loss is larger than on headlines (22% against 9%), but we cannot say why.** Dataset, summary length, number of epochs, pool size and article truncation all change together.
- **Scores are low from the start.** G0 reaches 8.2 ROUGE-2 with 3,250 training pairs.
- **Two-thirds of the articles are cut at 512 tokens,** so the model often cannot see the whole article.

---

## 10. What this means for the paper

**Claims that stand on this POC (3 seeds, two datasets):**

1. A recursive loop with human inputs and synthetic targets loses ROUGE-2 over 5 rounds: 2.3 points (9%) on headlines and 1.8 points (22%) on XL-Sum. On ROUGE-2, almost all of the loss comes from the loop, not from using model data once.
2. The damage is **extractive drift**: the loop amplifies the model's own preference for copying from the article. This was exploratory on headlines and **confirmed as a fixed hypothesis on XL-Sum**.
3. **Hidden-knowledge loss is large** on both datasets and appears after the very first synthetic round. ROUGE-2 misses it.
4. The copy bias sits mainly in the encoder on both datasets, and the embeddings carry no damage. The decoder matters on headlines, but not measurably on XL-Sum.
5. A small amount of human data repairs likelihood fast on both datasets, and copying on XL-Sum. Output quality recovers only in part. Starting from the collapsed model beats starting fresh on headlines at every size, but on XL-Sum only at 500 pairs.

**Claims to avoid:**
- "Rare words are lost first": not supported on either dataset. "Rare words are safe" is wrong too: rare-word recall falls on XL-Sum, along with the other groups.
- "Collapse reduces diversity": distinct-2 and vocabulary do not fall on either dataset. "There is no diversity loss at all" is also too strong: on XL-Sum more summaries share the same opening words.
- "Collapse is worse for real summaries than for headlines": too much differs between the two datasets.
- Anything from prevention or sampling stated as a result rather than a direction: one seed only.
- "First collapse study in Bangla" (plan section 10).

**Threats:**
- **One language, one model:** both datasets are Bangla news, and both use BanglaT5-small.
- **Small model:** 60M parameters.
- **The new story was found after seeing the headline data.** XL-Sum tested the copying and ROUGE-2 parts as fixed hypotheses; the encoder, repair and likelihood findings are still descriptive.
- **ROUGE-2 is a weak measure in both studies:** coarse on 7-word headlines, and low from the start on XL-Sum.
- **No LLM or human judgment yet.**

**For ACL (plan section 14), in order of value:**
1. The LLM judge and human check, now on both datasets.
2. 3 seeds for prevention, with an "original + 8,000" control.
3. A bigger BanglaT5 or a decoder-only model.

XL-Sum Bengali, first on the earlier list, is done.

The ARR deadline is 4 January 2027, 10 days from this update.

---

## 11. Still to do

| Item | Command / owner | Why it matters |
|---|---|---|
| LLM judge, 600 outputs (H_B, G1, G5 × 200) | not built yet | Faithful / complete / fluent. Checks whether longer, more extractive G5 headlines are actually worse to a reader. |
| 50-item human check of the judge | two people | Required before reporting the judge |
| Step 0 hand checks (`data/handcheck_50.csv`, `xlsum/data/handcheck_50.csv`) and the Kaggle dataset licence | you | Gate 0 items still open. XL-Sum's licence is CC BY-NC-SA 4.0 (dataset card). |

---

## Appendix A: real times vs plan guesses

| Job | Plan guess | Real (mean) |
|---|---|---|
| Train one model, 20K, 3 epochs | 15 min | 5.5 min (5.1–6.8) |
| Generate 20K summaries, beam 4 | 8 min | 3.9 min (2.9–6.6) |
| Generate + score 2K test items | 2 min | 0.5 + 0.2 min |
| Everything | 19.5 h | 5.8 h of GPU work |

Hardware: the remote server's GPU, not the RTX 4080 Super named in the plan. Times are from `results/timing.csv`.

## Appendix B: baselines

| Run | ROUGE-1 | ROUGE-2 | ROUGE-L | Rare recall | LaBSE | BERTScore |
|---|---|---|---|---|---|---|
| Lead-1 (first sentence) | 29.08 | 14.47 | 26.91 | 40.76 | 53.30 | 74.04 |
| BanglaT5-small, untuned | 26.60 | 13.64 | 23.94 | 27.56 | 54.34 | 72.48 |
| Pilot G0, 2K examples | 38.95 | 22.11 | 37.16 | 30.20 | 64.50 | 79.12 |
| G0, 20K (mean of 3 seeds) | 42.20 | 25.24 | 40.53 | 34.05 | 67.38 | 80.52 |

Lead-1 scores high on rare-word recall only because it is twice as long (17 words) and copied from the article.
