# Report: does a Bangla summarizer collapse when it trains on its own summaries?

**Status:** draft, updated 25 December 2026 with bootstrap intervals and the 8a breakdowns. Covers the main loop (3 seeds) and every section 8 experiment.
**Still pending:** the LLM judge with the 50-item human check, and the Step 0 hand check and licence.

Plan: [plan.md](plan.md). Settings: [config.yaml](config.yaml). All numbers: [results/summary.csv](results/summary.csv) and [results/report_numbers.json](results/report_numbers.json). Figures are rebuilt with `python src/report.py`.

---

## Decision

**Recommendation: go, with a changed story.** ROUGE-2 meets all three conditions of the collapse rule in plan section 9. The tail-loss story is not supported.

- **Collapse on ROUGE-2 is clear.** ROUGE-2 falls from G1 to G5 in all 3 seeds, by 2.33 points on average. The spread between seeds is only 0.29 points (8× smaller), and the 95% bootstrap interval excludes zero in every seed.
- **There is no reliable evidence of rare-word loss.** Rare-word recall, the second main metric, falls in seeds 1 and 2 but rises in seed 3, and every interval includes zero. It fails the decision rule. The intervals are wide (down to −3.2 points), so a small loss cannot be ruled out.
- **What is lost instead:** each round the model copies more from the article and writes longer headlines. Its likelihood of the human headlines also collapses (section 4).

The decision table in plan section 9 has no row for "ROUGE-2 drops, rare words flat". The nearest row is "clear collapse", but the tail-loss story that row assumed is not what we see.

Two conditions for "go":

1. **Change the story.** The new story is **extractive drift plus hidden-knowledge loss**, not tail loss. This story was found *after* seeing the results, so the paper must call it exploratory. It must not be presented as the pre-registered hypothesis.
2. **Replicate on XL-Sum Bengali.** The Kaggle "summaries" are newspaper headlines (median 7 words), so one more dataset with real summaries is needed before ACL.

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
| Medium | −0.92 (all seeds) |
| Common | −1.65 (all seeds) |

This does not support the tail-loss hypothesis. The medium and common groups have no bootstrap interval yet, so the ranking of the groups is descriptive. Number recall falls by 1.69 on average, but its interval includes zero in every seed (465 articles), so it is not a reliable loss. The share of numbers in the summary that appear in the article rises slightly, which fits more copying.

### The model drifts toward the article

![Copying and length by round](results/plots/fig5_drift.png)

| Mean of 3 seeds | Human summaries | H_B | G1 | G5 |
|---|---|---|---|---|
| Summary 3-grams copied from the article | 23.7% | 46.3% | 50.8% | **59.6%** |
| Length, words | 7.66 | 7.85 | 8.04 | **8.68** |
| Vocabulary size (2,000 outputs) | — | 5,783 | 5,959 | 6,276 |
| Distinct-2 | — | 88.1 | 88.1 | 88.2 |
| Share with a shared first 3 words | — | 2.6% | 3.0% | 3.5% |

This is the clearest signal in the study. Every round makes the outputs more extractive and longer, in every seed, and moves them further from human headline style. The model was already more extractive than humans (46% vs 24%), and **the loop amplifies the model's own bias.**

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

## 9. What this means for the paper

**Claims that stand on this POC (3 seeds):**

1. A recursive loop with human inputs and synthetic targets loses about 2.3 ROUGE-2 points over 5 rounds. Almost all of the loss comes from the loop, not from using model data once.
2. The damage is **extractive drift**: the loop amplifies the model's own preference for copying from the article. We found no reliable tail loss and no diversity loss.
3. **Hidden-knowledge loss is large** and appears after the very first synthetic round. ROUGE misses it.
4. The damage is in both the encoder and the decoder, not the embeddings. The copy bias sits mainly in the encoder.
5. A collapsed model plus human data beats a fresh model plus the same data, but it does not fully recover. Likelihood recovers fast; output quality recovers slowly.

**Claims to avoid:**
- "Rare words are lost first": this is not supported. "Rare words are safe" is not supported either; the intervals are too wide.
- "Collapse reduces diversity": the opposite holds here.
- Anything from prevention or sampling stated as a result rather than a direction: one seed only.
- "First collapse study in Bangla" (plan section 10).

**Threats:**
- **Single dataset and task:** the targets are headlines, not summaries.
- **Small model:** 60M parameters.
- **The new story was found after seeing the data.**
- **ROUGE-2 on 7-word outputs is coarse.**
- **No LLM or human judgment yet.**

**For ACL (plan section 14), in order of value:**
1. XL-Sum Bengali (real summaries).
2. 3 seeds for prevention, with an "original + 8,000" control.
3. A bigger BanglaT5 or a decoder-only model.
4. The LLM judge and human check.

The ARR deadline is 4 January 2027, 10 days from this update.

---

## 10. Still to do

| Item | Command / owner | Why it matters |
|---|---|---|
| Intervals for copy share, length and medium / common recall | small addition to `src/report.py`, run on the server | The new story rests on copying, which has seed-level evidence only so far. |
| LLM judge, 600 outputs (H_B, G1, G5 × 200) | not built yet | Faithful / complete / fluent. Checks whether longer, more extractive G5 headlines are actually worse to a reader. |
| 50-item human check of the judge | two people | Required before reporting the judge |
| Step 0 hand check (`data/handcheck_50.csv`) and dataset licence | you | Gate 0 items still open |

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
