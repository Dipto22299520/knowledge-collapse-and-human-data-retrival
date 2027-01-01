# English news summaries with BART: plan fixed before any result

Written 31 December 2026, before any model was trained on this data.

## Why

Everything we can rely on so far comes from one model (BanglaT5-small) and one dataset (Bangla headlines). The first attempt at a second dataset, XL-Sum Bengali, gave faulty starting models ([report.md](../report.md), section 9). This test changes the language, the dataset, the summary length and the model at once. If the findings hold, they are not tied to one setup. If they do not, we cannot say which change is the reason.

**Closest prior work:** Guo et al. (2024, arXiv 2311.09807) ran a similar loop on English XL-Sum with OPT-350M and measured diversity. They did not report copying or ROUGE, and they mixed in human data for story generation only.

## Data

XL-Sum English (`csebuetnlp/xlsum`, CC BY-NC-SA 4.0), one fixed revision.

- **Cleaning:** drop articles under 50 words, summaries under 5 words, and repeated articles or summaries. The copy in the official test set is the one that is kept.
- **Pools:** 5,000 test and 1,000 validation articles from the official test and validation sets; pools A and B of 20,000 each from the official training set, all drawn once (seed 20261231).
- **Near-copies:** a training article is dropped if it shares at least half of its 5-word runs with one test or validation article, or contains half of that article's runs.

## Model and training

`facebook/bart-base` (139M parameters), a fresh copy in every round. Same recipe as the headline study: 3 epochs of 20,000 pairs in batches of 32 = 1,875 steps, AdamW, 5% warmup, linear decay, plain cross-entropy, bf16, beam search with 4 beams, and no filter on the summaries.

- **Lengths:** articles are cut at 512 tokens (43% are longer), summaries at 48 tokens (95th percentile 42, rounded up to a multiple of 8).
- **Learning rate:** chosen once from 3e-5, 5e-5 and 1e-4 by validation ROUGE-2 of G0, seed 1, then frozen.
- **Health check on the same models, before the loop:** the chosen G0 must beat the first sentence of the article on ROUGE-2, and its most common first word may open at most twice the human share. If not, stop.

## Arms

G0 is trained on 20,000 human pairs (pool A). Rounds 1 to 5 alternate pools B and A, 3 seeds.

| Arm | Training data in each round |
|---|---|
| `main` | 20,000 summaries written by the previous model |
| `mix` | the same, but 2,000 of them (10%) are human |
| `last` | 1,686 steps on the 18,000 written by the model, then 189 steps on the same 2,000 human pairs, with a new warmup and decay. This is not our method (He et al. 2020, arXiv 1909.13788) |
| `first` | round 1 only: the two stages of `last` in the opposite order |

## Planned tests

"The three conditions" means: the predicted sign in all 3 seeds, a mean change of more than 2× the spread between seeds (max − min), and a 95% paired bootstrap interval that excludes zero in every seed.

| | Claim | Test |
|---|---|---|
| **H1** | Copying grows with no human data | `copy3` of `main` rises from G1 to G5, three conditions |
| **H2** | ROUGE-2 falls with no human data | ROUGE-2 of `main` falls from G1 to G5, three conditions |
| **H3** | Copying still grows with 10% human data mixed in | `copy3` of `mix` rises from G1 to G5, three conditions |
| **H4** | Human last copies less than mixing at no cost | `last` against `mix` at G5: `copy3` lower, three conditions; and mean ROUGE-2 difference zero or higher with no seed's interval entirely below zero |

- **"Better on ROUGE-2"** needs a higher score in all 3 seeds and an interval above zero for the seeds averaged.
- **"Stops the copying"** needs H4 and a rise in `copy3` of at most 2 points from G0 to G5.
- **"The order matters"** needs `last` to copy less than `first` in round 1, three conditions. Both restart the learning rate, so this separates order from the restart. It covers one round only.
- **If H1 fails,** the growth in copying is not general, and the paper's claim is limited to the Bangla setups.

Everything else is descriptive: precision and recall, ROUGE-1 and ROUGE-L, LaBSE, numbers, length, loss on human summaries, distinct-2, vocabulary, most common first word.

`copy3` is the share of a summary's 3-word runs that also occur in the article, lower-cased. ROUGE is Google's `rouge_score` with stemming.

## Where it runs

On Google Colab (A100) with [english_colab.ipynb](../english_colab.ipynb), which carries [src/english.py](../src/english.py). All arms and seeds run on the same kind of machine. The learning rate was chosen on the authors' PC. The notebook checks that the drawn articles are the same ones.

## Settings chosen before the loop (31 December 2026, validation articles only)

| Learning rate, G0 seed 1 | ROUGE-2 | Copied 3-grams | Most common first word |
|---|---|---|---|
| 3e-5 | 13.71 | 17.0% | 23.5% |
| **5e-5 (chosen)** | **14.28** | 16.6% | 23.4% |
| 1e-4 | 14.23 | 16.2% | 22.0% |
| Human summaries | | 5.7% | 20.4% |
| First sentence of the article | 1.81 | 100% | |

The health check passes: 14.28 against 1.81 on ROUGE-2, and 23.4% against a limit of 40.8% for the first word. Files: [tuning/](tuning).

## Changes

- **31 December 2026, before any round was trained:** the run moved from Colab to the authors' PC (RTX 5070 Ti, the machine that chose the learning rate), one seed after another. Same script, data and settings; the library versions are those of Colab except PyTorch (2.10 instead of 2.14).
- **31 December 2026, during the run:** each seed stopped once (in `last_s1_G2`, `mix_s2_G1` and `last_s3_G3`) because Windows would not replace the progress-bar file while it was being read. The file writing in `src/english.py` was fixed. The three unfinished rounds were trained again from the start; finished rounds were kept. Data, settings and scoring did not change.
