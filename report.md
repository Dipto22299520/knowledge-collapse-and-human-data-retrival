# Report: does a Bangla summarizer collapse when it trains on its own summaries?

**Update, 1 January 2027:** this report covers the first study only. Since then, giving human data last has stopped the copying over five rounds, and the main findings were confirmed in English. See the [README](README.md) for both. The phrase "hidden-knowledge loss" below was too strong: in Bangla, most of the ROUGE-2 drop comes from longer headlines ([length_plan.md](length_plan.md)).
**Status:** draft, updated 29 December 2026 with 3 seeds of prevention, a human-only control with equal training steps (section 7) and related work (section 12). Sections 1–8 cover the headline study, and section 9 the XL-Sum Bengali replication.
**Warning, 29 December 2026:** the XL-Sum models have a serious defect that these scores do not show: nearly all their summaries open with the same word (section 9). XL-Sum no longer counts as confirmation of the headline result.
**Still pending:** the LLM judge with the 50-item human check, and the Step 0 hand check and licence.

Plan: [plan.md](plan.md). Settings: [config.yaml](config.yaml). All numbers: [results/summary.csv](results/summary.csv) and [results/report_numbers.json](results/report_numbers.json). Figures are rebuilt with `python src/report.py`. XL-Sum has its own [plan](xlsum/plan.md), [settings](xlsum/config.yaml) and [results](xlsum/results/summary.csv).

---

## Decision

**Recommendation: go, with a changed story: collapse through extractive drift.** It was found in the headline study. XL-Sum Bengali then met the same rule, fixed before any model was trained on that data, **but with faulty starting models (section 9), so it is weak support, not confirmation.** The recommendation rests on headlines.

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

1. **Change the story.** The new story is **extractive drift plus hidden-knowledge loss**, not tail loss. It was found *after* seeing the headline results, so the paper must call the headline study exploratory for it. Extractive drift was then tested as a fixed hypothesis on XL-Sum, on faulty models (section 9); hidden-knowledge loss was only a secondary measure there.
2. **Replicate on XL-Sum Bengali: done.** The Kaggle "summaries" are newspaper headlines (median 7 words), so a dataset with real summaries was needed. Both hypotheses met the planned rule there, but the models turned out to be faulty (section 9), so **a sound second dataset or model is still missing.**

---

## 1. What ran

| | |
|---|---|
| Model | `csebuetnlp/banglat5_small`, full fine-tuning, bf16, every model from the original checkpoint |
| Data | 79,945 clean pairs (Kaggle, Prothom Alo). Gate 0 passed: verbatim copy rate 2.15%. |
| Pools | test 2,000 · val 1,000 · A 20,000 · B 20,000 · C 10,000 |
| Training | 3 epochs, batch 32, lr 5e-4, **last checkpoint always** (`best/` saved but not used) |
| Decoding | beam 4 for training summaries and for test |
| Runs | G0–G5 + H_B × 3 seeds, baselines, part swaps, 18 cure runs, 2 prevention chains × 3 seeds, 9 human-only control runs, 1 sampling chain |
| Real compute | 5.8 GPU hours for the original study (plan estimate: 19.5 h); prevention seeds 2–3 and the human-only controls came later |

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

**There is no diversity loss.** Distinct-2 is flat and vocabulary *grows*, because copying pulls in more article words. This differs from Guo et al. (2024), who found falling diversity on English XL-Sum summaries. Human input articles alone do not explain the difference, because Guo et al. also regenerate summaries for their original training examples. Their model (OPT-350M, decoder-only), language and decoding (nucleus sampling with p = 0.1 and temperature 0.3, against our beam search) all differ from ours. We have not tested which one matters.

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

- **The control passes.** Starting from G5 beats starting fresh at every *n*, in every seed. So the collapsed model still holds useful task knowledge, and the human data really repairs it rather than retraining from zero. Undertraining of the fresh model does not explain this at 4,000 pairs: given 1,875 steps instead of 375, the fresh model reaches 22.28, still below the 23.89 from G5 in every seed (+1.15 / +1.91 / +1.77). The 500 and 2,000 sizes were not rerun this way.
- **Repair is partial.** Even 4,000 pairs recover only half the loop loss, and no run reaches G1 (24.99).
- **Likelihood recovers almost at once.** 500 pairs take NLL from 4.04 to 2.19, already better than G1's 2.77. So the hidden-knowledge damage is shallow and cheap to fix. The damage to what the model actually generates is deeper.

---

## 7. Prevention: mix human data into every round (8d, 3 seeds)

In every round, 10% or 20% of the synthetic summaries are replaced with human ones. The same positions are picked every round, so over the two alternating pools the 10% chain sees 4,000 distinct human pairs and the 20% chain sees 8,000.

| Mean of 3 seeds | ROUGE-2 G1 | ROUGE-2 G5 | Loop loss | Copied 3-grams, G1 → G5 | G5 NLL |
|---|---|---|---|---|---|
| Main (0% human) | 24.99 | 22.65 | 2.33 | 50.8% → 59.6% (+8.8) | 4.04 |
| 10% human per round | 24.91 | 23.18 | 1.73 | 51.2% → 61.1% (+9.9) | 2.88 |
| 20% human per round | 25.06 | 23.40 | 1.67 | 51.1% → 60.8% (+9.7) | 2.52 |

- **Mixing does not stop the copying.** Copying rises about as much as in the main chain, in every seed.
- **The ROUGE-2 benefit is small and not proven.** G5 ends higher than the main chain in every seed: +0.88 / +0.65 / +0.06 for 10% and +1.06 / +0.90 / +0.28 for 20%. Both fail the 2× seed-spread condition.
- **Mixing protects likelihood strongly:** NLL 2.88 and 2.52 against 4.04, in every seed.

### Is the loop better than using the human pairs alone?

The control trains the original model on 4,000 or 8,000 human pairs from pool C. The section 6 runs give a model 3 epochs over its own small set, so 4,000 pairs get only 375 steps, while each chain round gets 1,875. The control was therefore also run with 1,875 steps. Both versions are shown.

| Mean of 3 seeds | Human pairs | Steps | ROUGE-2 | LaBSE | Copied 3-grams | NLL |
|---|---|---|---|---|---|---|
| Human only | 4,000 | 375 | 22.56 | 64.25 | 47.7% | 2.52 |
| Human only | 4,000 | 1,875 | 22.28 | 65.48 | **40.2%** | 2.37 |
| 10% chain, G5 | 4,000 | 1,875 per round | **23.18** | 65.10 | 61.1% | 2.88 |
| Human only | 8,000 | 750 | 21.08 | 60.99 | 47.7% | 2.38 |
| Human only | 8,000 | 1,875 | **24.04** | **66.79** | **43.2%** | 2.00 |
| 20% chain, G5 | 8,000 | 1,875 per round | 23.40 | 65.30 | 60.8% | 2.52 |

- **ROUGE-2 depends on how much human data there is.** At equal steps, the 10% chain beats 4,000 human pairs alone (+0.80 / +1.36 / +0.55), but the 20% chain loses to 8,000 human pairs alone (−0.16 / −0.69 / −1.07). The sign holds in all 3 seeds, but both gaps fail the 2× seed-spread condition, so neither is a firm result.
- **The chains copy far more than human-only training:** +21.0 points at 4,000 pairs and +17.7 at 8,000, more than 8× the seed spread.
- **Human-only training also gives better likelihood** at both sizes (by about 0.5 nats/token).
- **Synthetic data helps when used once.** G1 of the 20% chain scores 25.06, above the 24.04 of 8,000 human pairs alone, in every seed. By G5 that advantage is gone.
- **The 750-step run is not a fair control.** It scores below 4,000 pairs, and its outputs have odd openings: 14% start with "দেশের" and about half start with a quote mark, against 0.1% and 4% of human headlines. Both artefacts disappear at 1,875 steps, so it was undertrained.

**Limits of this comparison:** headlines only; no bootstrap intervals yet; the control uses pool C while the chains use pools A and B. The 1,875-step and 8,000-pair controls ran on a second machine (RTX 5070 Ti). Retraining one server run there (4,000 pairs, seed 1) gave ROUGE-2 22.73 against 22.55 and copying 47.7% against 47.5%. The steps were equalized after seeing the 750-step result, so this control is exploratory.

Seed 1 by round, including the sampling chain of section 8:

![Variants, seed 1](results/plots/fig7_variants_seed1.png)

---

## 8. Is it only beam search? (8e, seed 1 only)

With top-p 0.95 sampling for the training summaries (test decoding stays beam 4):

- **Sampled summaries start worse:** G1 = 24.03, against 25.02 with beam.
- **The loop loss is the same:** 2.40 vs 2.47 for beam. **Collapse is not caused by beam search.**
- **Sampling keeps the distribution closer to human:** G5 NLL is 3.26 vs 4.07. It ends lower on ROUGE-2 (21.63), with the longest outputs (9.1 words) and the largest vocabulary.

---

## 9. Replication on XL-Sum Bengali

**Both hypotheses met the planned rule, but the models were faulty, so we do not call this a confirmation.** [The plan](xlsum/plan.md) fixed the hypotheses and the rule before any model was trained on this data. Each hypothesis needed the predicted sign in all 3 seeds, a mean change of more than 2× the seed spread, and a 95% bootstrap interval that excludes zero in every seed.

### Warning: the models open almost every summary with the same word

Found on 29 December 2026 by reading outputs, after the replication had been written up. It was measured on starting models retrained on a second machine with the same data and settings (3 seeds, 1,012 test articles).

| | Human summaries | Before the loop (G0) | G5, mixing in 10% human data |
|---|---|---|---|
| Summary opens with a form of "বাংলাদেশ" | 23% | 91% | 100% |
| Mentions "বাংলাদেশ" when the article never does | 5% | about 42% | about 47% |

- **The fault is there before any loop,** in models trained only on human summaries. The loop makes it worse.
- **The scores missed it.** Gate 1 passed, and ROUGE, LaBSE and distinct-2 gave no clear signal. The one hint was that 36–38% of summaries share their first three words with another.
- **The replication's own models were not checked directly,** because their outputs are on the other machine. They are probably affected too: their G0 shares openings about as often (36%, against 37% for the retrained ones).
- **Longer training does not fix it.** With 30 epochs instead of 10 (seed 1, 500 validation articles), 87% still open this way, against 92%, and ROUGE-2 falls from 9.14 to 7.90. The cause is unknown.
- **The headline models checked so far do not have it:** their most common first word opens at most 1.4% of outputs. These are the human-only models trained for 1,875 steps on 4,000 or 8,000 pairs.

**What remains valid:** the measured changes in copying and ROUGE-2. **What does not:** treating them as what happens to a working summarizer.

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
| **H1:** ROUGE-2 falls | −2.09 [−2.66, −1.54] | −1.39 [−1.93, −0.86] | −1.80 [−2.39, −1.19] | **−1.76** | 0.70 (2.5×) | rule met |
| **H2:** copied 3-grams rise | +26.0 [24.6, 27.5] | +24.3 [22.7, 25.8] | +23.9 [22.3, 25.6] | **+24.8** | 2.10 (11.8×) | rule met |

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

**Diversity gives a mixed picture.** Distinct-2 rises (79.4 → 82.7) and vocabulary grows (5,228 → 5,811), as copying would predict. But the share of summaries whose first 3 words also open another summary rises from 38% to 49%, against 36% for H_B. On headlines it stayed near 3%. The warning above shows what is behind this.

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
- **The models are faulty before the loop** (see the warning above).
- **Scores are low from the start.** G0 reaches 8.2 ROUGE-2 with 3,250 training pairs.
- **Two-thirds of the articles are cut at 512 tokens,** so the model often cannot see the whole article.

---

## 10. What this means for the paper

**Claims that stand on this POC (3 seeds).** They rest on headlines. XL-Sum numbers come from faulty models (section 9) and only show the same direction:

1. A recursive loop with human inputs and synthetic targets loses ROUGE-2 over 5 rounds: 2.3 points (9%) on headlines and 1.8 points (22%) on XL-Sum. On ROUGE-2, almost all of the loss comes from the loop, not from using model data once.
2. The damage is **extractive drift**: the loop amplifies the model's own preference for copying from the article. This was exploratory on headlines and still needs a sound confirmation: XL-Sum met the fixed rule, but with faulty models.
3. **Hidden-knowledge loss is large** on both datasets and appears after the very first synthetic round. ROUGE-2 misses it.
4. The copy bias sits mainly in the encoder on both datasets, and the embeddings carry no damage. The decoder matters on headlines, but not measurably on XL-Sum.
5. A small amount of human data repairs likelihood fast on both datasets, and copying on XL-Sum. ROUGE-2 recovers only in part. Starting from the collapsed model beats starting fresh on headlines at every size, but on XL-Sum only at 500 pairs.
6. **Mixing in 10–20% human data each round does not stop the copying** (3 seeds, headlines only). It protects likelihood, and its ROUGE-2 benefit is small and fails the seed-spread condition. The same number of human pairs used alone gives far less copying.

**Claims to avoid:**
- "Rare words are lost first": not supported on either dataset. "Rare words are safe" is wrong too: rare-word recall falls on XL-Sum, along with the other groups.
- "Collapse reduces diversity": distinct-2 and vocabulary do not fall on either dataset. "There is no diversity loss at all" is also too strong: on XL-Sum more summaries share the same opening words.
- "Confirmed on a second dataset": the XL-Sum models were faulty before the loop (section 9).
- "Collapse is worse for real summaries than for headlines": too much differs between the two datasets.
- Anything from sampling stated as a result rather than a direction: one seed only.
- "Mixing beats human data alone" or the reverse, on ROUGE-2: the direction flips between 4,000 and 8,000 pairs, and neither gap passes the seed-spread condition.
- "Summary quality falls": ROUGE-2 and similarity to the human summary fall and copying rises. Whether readers find the summaries worse is not tested yet.
- "Training on model summaries increases copying" as our discovery: known for one round (section 12).
- "First collapse study in Bangla" (plan section 10).

**Threats:**
- **One language, one model:** both datasets are Bangla news, and both use BanglaT5-small.
- **Small model:** 60M parameters.
- **No sound second dataset:** the XL-Sum models open nearly every summary with the same word.
- **The new story was found after seeing the headline data.** XL-Sum tested the copying and ROUGE-2 parts as fixed hypotheses; the encoder, repair and likelihood findings are still descriptive.
- **ROUGE-2 is a weak measure in both studies:** coarse on 7-word headlines, and low from the start on XL-Sum.
- **No LLM or human judgment yet.**

**For ACL (plan section 14), in order of value:**
1. The LLM judge and human check, now on both datasets.
2. A bigger BanglaT5 or a decoder-only model.

XL-Sum Bengali and 3 seeds of prevention with an "original + 8,000" control, both on the earlier list, are done.

The ARR deadline is 4 January 2027, 6 days from this update.

---

## 11. Still to do

| Item | Command / owner | Why it matters |
|---|---|---|
| LLM judge, 600 outputs (H_B, G1, G5 × 200) | not built yet | Faithful / complete / fluent. Checks whether longer, more extractive G5 headlines are actually worse to a reader. |
| 50-item human check of the judge | two people | Required before reporting the judge |
| Bootstrap intervals for prevention and the human-only control | needs the per-article files from both machines | Section 7 rests on the seed-spread check only |
| Step 0 hand checks (`data/handcheck_50.csv`, `xlsum/data/handcheck_50.csv`) and the Kaggle dataset licence | you | Gate 0 items still open. XL-Sum's licence is CC BY-NC-SA 4.0 (dataset card). |

---

## 12. Related work and what is new

Search done on 29 December 2026. It was broad but not exhaustive.

| Paper | What it shows | What it does not cover |
|---|---|---|
| [Guo et al., Findings of NAACL 2024](https://arxiv.org/abs/2311.09807) (closest) | Six rounds of recursive fine-tuning (OPT-350M, from the base model each time) on three English tasks, including news summarization on XL-Sum. Lexical and syntactic diversity fall. Adding fresh human data (10% subsets) "only minimally mitigates" the fall; **they tested this on story writing only**, not on summarization (corrected 1 January 2027). | Copying from the article, ROUGE, where the damage sits, repair |
| [Zhang et al., ACL 2022](https://arxiv.org/abs/2106.03441) | Students trained on teacher-written summaries copy more. On CNN/DailyMail, novel 3-grams are 75.5% for students trained on human summaries and 24.4% for students trained on teacher summaries. | More than one round |
| [Song et al., Findings of EMNLP 2023](https://aclanthology.org/2023.findings-emnlp.468.pdf) | Sequence-level distillation reduces abstractiveness, with a method to counter it | A recursive loop |
| [Yi et al., 2025 (arXiv 2510.16657)](https://arxiv.org/pdf/2510.16657) | Iterative retraining of SmolLM2-135M on XSum. Without filtering, ROUGE-1 only fluctuates around its start over 15 rounds. | Copying |
| [Shetty, 2026 preprint](https://globalresearchspace.com/space?star=W7239413904) | Five generations of multilingual collapse, including Bengali. **Only the abstract was seen, through an aggregator; read it before citing.** | By its abstract, not a summarization study |

**What this means for our claims:**

- **Not new:** that model-written summaries make a summarizer copy more (one round), that recursive training was tried on summarization, or that collapse was studied in Bengali.
- **New, as far as this search shows:** copying keeps growing round after round while the articles stay human, distinct-2 and vocabulary do not reveal it, and part swaps place most of the copying drift in the encoder.
- **Must be discussed:** Guo et al. find falling diversity on English XL-Sum and we do not on Bengali XL-Sum.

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

---

## 13. Can the copying be fixed? (ruler experiment, headlines seed 3 still running)

**Not with what we tried so far.** Method, rules and limits: [xlsum/fix_plan.md](xlsum/fix_plan.md) and [fix_plan.md](fix_plan.md). Success needs less copying than usual mixing **and** no loss of ROUGE-2.

**XL-Sum (faulty models, see section 9), round 5, mean of 3 seeds:**

| Arm | Copied 3-grams | ROUGE-2 | LaBSE | Planned test |
|---|---|---|---|---|
| Before the loop | 32.8% | 8.16 | 61.7 | — |
| `mix`: usual mixing, 10% human | 74.0% | 6.15 | 56.5 | baseline |
| `both`: ruler + encoder protection (**planned main method**) | 13.9% | 4.43 | 54.7 | **fail** |
| `encoder` | 17.0% | 4.07 | 51.4 | fail |
| `ruler` | 25.7% | 6.52 | 58.8 | pass |
| `pick` | 63.3% | 6.51 | 57.7 | pass |
| `sample` | 60.9% | 6.11 | 57.2 | fail (ROUGE-2) |

**Headlines, with `ruler` named as the main method beforehand, round 5, two seeds:**

| `ruler` − `mix` | Seed 1 | Seed 2 |
|---|---|---|
| Copied 3-grams | −20.4 [−21.5, −19.2] | −23.5 [−24.7, −22.3] |
| ROUGE-2 | **−1.24 [−2.04, −0.51]** | −0.71 [−1.45, 0.07] |
| ROUGE-L | −0.23 [−0.95, 0.50] | +0.20 [−0.50, 0.95] |
| LaBSE | +0.26 [−0.39, 0.83] | +0.44 [−0.14, 1.03] |

- **The ruler fails on headlines.** Seed 1 alone breaks the ROUGE-2 condition.
- **It does stop the copying:** 38.5% on average, below the 45.9% before the loop.
- **Quality falls anyway.** Against the starting model, the ruler loses 3.04 and 2.73 ROUGE-2 points, and `mix` loses 1.81 and 2.02. This suggests that copying is a symptom and not the cause of the loss. It is a lead found after seeing the results, not a tested claim.

