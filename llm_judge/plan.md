# LLM judges: rules fixed before any rating

Written 1 January 2027. All other scores were known. No LLM had rated any output of this project.

**Question:** ROUGE, LaBSE and BERTScore compare an output with one human summary. Do readers that see the article agree that the loop hurts, and that human data given last (and checked first) helps?

## What is rated

- **1,000 test articles per language**, drawn at random from the 5,000 test articles. The draw never looks at outputs.
- **Each article uses one training seed.** The three seeds take turns, so each covers a third of the articles.
- **Shown together, in random order and without names:**
  - Bangla: the human headline, G0, and round 5 of `mix` and `last`
  - English: the human summary, G0, and round 5 of `main`, `mix`, `last` and `full`
- Identical texts are shown once and share the rating.

## Judges

1. `google/gemini-3.5-flash-lite`
2. `openai/gpt-5.4-nano`

Two companies, so that one model's taste does not decide. Neither made any text in this study. Reserve, if one fails the check below: `anthropic/claude-haiku-5.5`.

## What a judge answers, for every text

1. The shortest part that the article does not support, quoted (empty if none)
2. **True?** Yes only if everything it says is in the article
3. **Main news?** Does it give the article's main news
4. **Quality, 1 to 5,** with the same five descriptions that our human readers get

## A judge must pass a check first

120 **validation** articles per language, with texts whose answer we know. No test article is used.

| Text | Right answer | Needed |
|---|---|---|
| The article's first sentence (60 articles) | true | 90% |
| A sentence of the article with one number changed (the other 60) | not true | 80% |
| The human summary of another article | not true | 90% |

It must pass in both languages. If it fails with the lowest reasoning setting, it gets the next one (`low`, then `medium`). If it still fails, the reserve takes its place. The check also shows how each judge rates the article's own human summary; that has no right answer and decides nothing.

## Planned tests

Paired by article, 95% bootstrap interval over the articles. **A claim holds only if it holds for both judges:** the predicted sign, and an interval that excludes zero. If only one judge agrees, we say "mixed".

| | Claim | Language | Test |
|---|---|---|---|
| **L1** | The loop lowers quality | Bangla | `mix` G5 below G0 |
| **L2** | Human data last is better than mixed in | Bangla | `last` G5 above `mix` G5 |
| **L3** | The loop lowers quality | English | `mix` G5 below G0 |
| **L4** | Checked human data last is better than mixed in | English | `full` G5 above `mix` G5 |
| **L5** | Human data last teaches the model to invent | English | `last` G5 true less often than G0 |
| **L6** | The check helps against that | English | `full` G5 true more often than `last` G5 |

L1 to L4 are about quality, L5 and L6 about truth.

**Expected against us, and reported next to L2 and L4:** outputs of `mix` are probably true more often than those of `last` and `full`, because a copied phrase is rarely false. An earlier entailment model saw this too.

All results are reported, whichever way they go. No second draw of articles, and no change of the questions after the first test article has been rated.

## Agreement

- Between the two judges: Cohen's kappa for truth, quadratic-weighted kappa for quality.
- With people: both judges also rate the 80 articles of [human_eval/plan.md](../human_eval/plan.md), with exactly the texts that our two readers see. Same kappas, against each reader in turn, then averaged. Below 0.4 we call the judges unreliable on that question.

## Limits

- LLM judges can share blind spots, and may like fluent or long texts. They do not replace people.
- One rating per text and judge.

## Changes

- 1 January 2027, before any rating: GPT-5.4 nano and Claude Haiku 5.5 swapped places. Claude helped to write the code of this project, so it is the reserve and not one of the two judges.
