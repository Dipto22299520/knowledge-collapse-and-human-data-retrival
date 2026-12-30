# Human rating of headlines: rules fixed before any rating

Written 30 December 2026. Neither reader has seen anything yet.

**Question:** the scores say headlines drift during the loop. Do people find them less true or worse?

## What is rated

- **80 articles** drawn at random from the 2,000 test articles, among those of at most 250 words (about half of them). The draw never looks at model outputs.
- **Two readers, 50 articles each:** 20 are the same for both, to measure agreement, and 30 differ.
- **Four headlines per article,** in random order and unlabelled: the human headline, the model before the loop (`g0`), and round 5 of `mix` and `ruler`. Identical headlines are shown once and share the rating.
- Each article uses one training seed. The three seeds are spread evenly.

## What readers answer

1. **Is it true?** Yes, no, or cannot tell, judged only from the article shown.
2. **How good is it as a headline?** 1 to 5.

## How it is analysed

- For each article and system, average the readers who rated it. Compare systems article by article, with a 95% paired bootstrap interval.
- **Main comparison:** `mix` against `g0`, on the share of false headlines and on quality.
- **Second comparison:** `ruler` against `mix`, on the same two.
- A difference counts only if its interval excludes zero. "Cannot tell" is left out of the false share and reported separately.
- Agreement on the shared articles: Cohen's kappa for truth and quadratic-weighted kappa for quality. If kappa is below 0.4, the ratings are called unreliable in the paper.

## Limits

- With 80 articles, only large differences can be detected. "No clear difference" will not mean "no difference".
- Short articles only, so errors on long articles are not covered.
- The two readers are known to the author. How they were recruited, their native language and any payment go in the paper.
