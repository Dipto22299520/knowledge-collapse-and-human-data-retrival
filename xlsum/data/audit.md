# Data audit (plan section 4)

Dataset: `data/raw/xlsum_bengali.csv` (HuggingFace csebuetnlp/xlsum, bengali). All text passed through `csebuetnlp/normalizer` first. Lengths in words use the project word regex; tokens use the `csebuetnlp/banglat5_small` tokenizer (slow).

## Rows

| Step | Rows |
|---|---|
| Raw | 10,126 |
| Missing values (category / summary / text) | 0 / 0 / 0 |
| Removed: empty after normalizing | 0 |
| Removed: exact duplicate articles | 0 (of which identical pairs: 0) |
| Removed: near-duplicate articles (Jaccard ≥ 0.8, word 5-grams) | 2 in 2 clusters |
| **Clean** | **10,124** |

Duplicate summaries left after dedup (same headline, different article): 9

## Length

| | median | 95th pct | mean | max |
|---|---|---|---|---|
| Article, words | 518 | 1245.85 | 582.6 | 3777 |
| Article, tokens | 658 | 1598 | 742.1 | 4788 |
| Summary, words | 22 | 38 | 22.9 | 119 |
| Summary, tokens | 27 | 49 | 29.1 | 160 |
| Summary, sentences | 1 | 3 | 1.4 | 11 |

- Articles cut at 512 tokens: **67.28%**
- `<unk>` share: articles 0.0044%, summaries 0.0044%
- Recommended max summary length (95th pct tokens, rounded up to ×8): **56** (2.38% of summaries are longer)
- Summaries with more than one sentence: 29.82%; ending with '।': 94.99%

## Copying

| Check | Value |
|---|---|
| **Copy rate:** summary appears word for word in the article | **0.5%** |
| Summary is exactly the first sentence | 0.2% |
| Summary vs first sentence ROUGE-L ≥ 0.8 | 0.49% |
| Mean ROUGE-L, summary vs first sentence | 0.1218 |
| Share of summary words not in the article (mean / median) | 0.3788 / 0.3684 |
| Share of summary bigrams found in the article (mean) | 0.2002 |
| Summaries containing a number | 23.86% |
| Of those numbers, share found in the article (mean) | 0.49 |

## Categories (clean)

| Category | Rows |
|---|---|
| bbc | 10,124 |

## Gate 0

Rule: FAIL if more than 50% of summaries appear word for word in the article.

Result: copy rate 0.5% → **PASS**

## Still to do by hand

- [ ] Licence: CC BY-NC-SA 4.0 (from the dataset card).
- [ ] Hand check: label the 50 pairs in `data/handcheck_50.csv`.
