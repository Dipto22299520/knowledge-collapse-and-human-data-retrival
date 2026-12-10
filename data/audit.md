# Data audit (plan section 4)

Dataset: `data/raw/text_summarization.csv` (Kaggle hasanmoni/bengali-text-summarization). All text passed through `csebuetnlp/normalizer` first. Lengths in words use the project word regex; tokens use the `csebuetnlp/banglat5_small` tokenizer (slow).

## Rows

| Step | Rows |
|---|---|
| Raw | 80,331 |
| Missing values (category / summary / text) | 0 / 0 / 8 |
| Removed: empty after normalizing | 8 |
| Removed: exact duplicate articles | 192 (of which identical pairs: 173) |
| Removed: near-duplicate articles (Jaccard ≥ 0.8, word 5-grams) | 186 in 181 clusters |
| **Clean** | **79,945** |

Duplicate summaries left after dedup (same headline, different article): 1381

## Length

| | median | 95th pct | mean | max |
|---|---|---|---|---|
| Article, words | 252 | 650 | 298.8 | 9437 |
| Article, tokens | 324 | 849 | 387.4 | 23589 |
| Summary, words | 7 | 9 | 7.6 | 370 |
| Summary, tokens | 10 | 14 | 10.3 | 621 |
| Summary, sentences | 1 | 1 | 1 | 5 |

- Articles cut at 512 tokens: **20.4%**
- `<unk>` share: articles 0.0382%, summaries 0.0059%
- Recommended max summary length (95th pct tokens, rounded up to ×8): **16** (0.92% of summaries are longer)
- Summaries with more than one sentence: 0.31%; ending with '।': 0.01%

## Copying

| Check | Value |
|---|---|
| **Copy rate:** summary appears word for word in the article | **2.15%** |
| Summary is exactly the first sentence | 0.1% |
| Summary vs first sentence ROUGE-L ≥ 0.8 | 0.91% |
| Mean ROUGE-L, summary vs first sentence | 0.2747 |
| Share of summary words not in the article (mean / median) | 0.1999 / 0.1429 |
| Share of summary bigrams found in the article (mean) | 0.4224 |
| Summaries containing a number | 23.82% |
| Of those numbers, share found in the article (mean) | 0.7377 |

## Categories (clean)

| Category | Rows |
|---|---|
| bangladesh | 56,749 |
| international | 6,072 |
| economy | 4,534 |
| sports | 3,777 |
| entertainment | 2,112 |
| northamerica | 1,415 |
| technology | 1,239 |
| education | 963 |
| opinion | 906 |
| durporobash | 632 |
| life-style | 631 |
| we-are | 256 |
| onnoalo | 117 |
| roshalo | 114 |
| trust | 92 |
| special-supplement | 64 |
| bondhushava | 61 |
| pachmisheli | 61 |
| protichinta | 55 |
| kishoralo | 41 |
| nagorik-kantho | 31 |
| chakri-bakri | 20 |
| tarunno | 2 |
| events | 1 |

## Gate 0

Rule: FAIL if more than 50% of summaries appear word for word in the article.

Result: copy rate 2.15% → **PASS**

## Still to do by hand

- [ ] Licence: read it on the Kaggle page (not checked by script).
- [ ] Hand check: label the 50 pairs in `data/handcheck_50.csv`.
