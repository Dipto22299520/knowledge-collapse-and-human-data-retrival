# Copying creep: what happens when a summarizer learns from its own output

A summarizer is trained on human summaries (G0). It writes summaries for new articles, a fresh model trains on those, and so on for five rounds (G1 to G5). The articles are always written by people; only the summaries are recycled. What changes, and how should a little human data be used to stop it?

## Status, 1 January 2027

Two studies, 3 seeds each, 20,000 training pairs per round:

| Study | Model | Data |
|---|---|---|
| Bangla | BanglaT5-small (60M) | news headlines, about 8 words |
| English | BART-base (139M) | XL-Sum, one-sentence summaries, about 21 words |

### What we found

Round 5, mean of 3 seeds, 5,000 test articles that no model was trained on. "Human" means 2,000 human summaries per round, the same ones in both columns. The Bangla chain with no human data was scored on a different test set of 2,000 articles, where it copied 45.7% before the loop and 59.6% after it.

| | | Before the loop | No human data | 10% human, mixed in | 10% human, given last | People |
|---|---|---|---|---|---|---|
| **Copied 3-word phrases** | Bangla | 45.5% | see above | 61.1% | **44.3%** | 24% |
| | English | 16.8% | 30.5% | 34.1% | **14.0%** | 6% |
| **ROUGE-2** | Bangla | 26.0 | see above | 23.5 | **24.4** | |
| | English | 14.3 | 10.9 | 10.8 | **11.8** | |
| **Summaries with a number that is not in the article** | Bangla | 4.4% | | 3.3% | 4.5% | 6% |
| | English | 5.9% | 3.9% | 2.7% | **12.2%** | 18% |

1. **Copying creep.** Copying grows in every round, in both languages. Distinct-2, a common diversity score, does not fall and gives no warning.
2. **Mixing in human data does not slow the copying.** Giving it more weight in the loss does not help either.
3. **Giving the same human data last stops the copying** and keeps more ROUGE-2. Both tests were fixed in advance ([last_plan.md](last_plan.md), [xlsum_en/plan.md](xlsum_en/plan.md)). The recipe is not ours: it was used for self-training by [He et al. (2020)](https://arxiv.org/abs/1909.13788). New here is the test in a repeated loop.
4. **It has a price in English.** The model starts to invent numbers, uses stock phrases and sometimes gets stuck repeating itself. In Bangla this does not happen. This was seen by reading outputs, not planned.
5. **The invention comes from the human data, and a check removes most of what it can see.** Human XL-Sum summaries often contain facts that are not in the article. We used only those whose numbers and names are in the article. Both steps had rules fixed in advance. Such filtering is known from ordinary training ([Nan et al. 2021](https://arxiv.org/abs/2102.09130)); new is its use inside the loop.
   - **Dropping what fails** ([rules](xlsum_en/checked_plan.md)): fewer than half are left. Summaries with a new number (in digits) fall from 12.2% to 2.7%. An equally small random set does not help in round 1 (8.2% against 3.2%). But ROUGE-2 is 11.2 instead of 11.8, so the test for "no loss" fails.
   - **Replacing what fails until 2,000 have passed** ([rules](xlsum_en/full_plan.md)): ROUGE-2 is back at 11.8, copying is 15.2%, new numbers 2.4%. So checking costs no ROUGE-2 when the set stays as large. The cost is elsewhere: about 4,200 to 4,400 human summaries are screened per round.
   - **What the check misses, the model still learns.** The check reads digits and names. Invented numbers written as words ("dozens") stay as common as without it (6.9% against 7.0%). Digits and words together fall from 18.1% to 9.2%; before the loop it was 9.8%. This count was not planned.
   - **An independent entailment model** scores the larger checked set higher in every seed (64.6 against 59.6 on average), but the seeds differ too much, so that planned test fails. Before the loop it was 75.8.

### What failed

- **The ruler** (pick synthetic summaries whose copying matches human ones): copying falls to 38.7%, but ROUGE-2 is lower than with mixing in all 3 seeds ([fix_plan.md](fix_plan.md)).
- **A learned judge** that picks the most human-like candidate: gains 0.1 to 0.4 ROUGE-2 points where 1.0 was required ([judge_plan.md](judge_plan.md)).
- **Counting human examples 3 or 9 times, and a contrast term** ([boost_plan.md](boost_plan.md)).
- **XL-Sum Bengali as a second dataset:** the models were faulty before the loop. About 91% of their summaries open with a form of "বাংলাদেশ", against 23% for humans. Details: [report.md, section 9](report.md).

### Known weaknesses

- Small models, and no human ratings yet (two Bangla readers, [rules](human_eval/plan.md)).
- Language, dataset, summary length and model all change between the two studies, so the human data may not be the only reason why only the English model starts to invent. The check was tested in English only, it reads digits and names only, and its random control covers one round.
- Closest prior work: [Guo et al. (2024)](https://arxiv.org/abs/2311.09807) ran a similar loop, including English news summarization, and measured diversity. They tested mixing in human data on story writing only, and did not report copying or ROUGE.

### Where to look

| | |
|---|---|
| Full report of the first study (Bangla), with intervals | [report.md](report.md) |
| Human data last | [src/last.py](src/last.py), [results/last_rounds.csv](results/last_rounds.csv) |
| English study | [src/english.py](src/english.py), [xlsum_en/results/](xlsum_en/results) |
| Human data last, checked first | [src/checked.py](src/checked.py), [xlsum_en/results/checked_verdict.json](xlsum_en/results/checked_verdict.json), [xlsum_en/results/full_verdict.json](xlsum_en/results/full_verdict.json) |
| LLM judges (one of the six planned claims holds) | [llm_judge/plan.md](llm_judge/plan.md), [llm_judge/results.json](llm_judge/results.json), [src/llm_judge.py](src/llm_judge.py) |
| BERTScore | [src/bertscores.py](src/bertscores.py), [results/bertscore.csv](results/bertscore.csv) |
| Invented numbers, stock phrases, diversity | [src/side_effects.py](src/side_effects.py), [results/side_effects.csv](results/side_effects.csv) |
| Original design | [plan.md](plan.md) |
| The ruler and the other fixes | [src/fix.py](src/fix.py), analysis in [src/fix_report.py](src/fix_report.py) |
| Bigger model | [src/big.py](src/big.py) |
| Human rating | [src/human_eval.py](src/human_eval.py) |
| Numbers | [results/summary.csv](results/summary.csv) (main study), [results/fix_rounds.csv](results/fix_rounds.csv) and [results/fix_comparisons.csv](results/fix_comparisons.csv) (ruler), the same names under [xlsum/results/](xlsum/results) |

---

## Main study

- Model: `csebuetnlp/banglat5_small`, full fine-tuning, bf16
- Data: Kaggle `hasanmoni/bengali-text-summarization` (80,331 Prothom Alo article–headline pairs)
- Frozen settings: [config.yaml](config.yaml)

## Setup on the remote GPU server

```bash
git clone https://github.com/Dipto22299520/knowledge-collapse-and-human-data-retrival.git
cd knowledge-collapse-and-human-data-retrival

python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cu128   # match the server's CUDA
pip install -r requirements.txt

# data: either download (needs a Kaggle API token in ~/.kaggle/kaggle.json) ...
python src/get_data.py
# ... or copy the zip from your laptop:  scp archive.zip user@server:~/  then
python src/get_data.py --zip ~/archive.zip

python -m pytest tests -q          # metric checks: gold vs gold = 1.0, shuffled gold is low
```

Run long jobs inside `tmux` so they survive a dropped SSH session:

```bash
tmux new -s collapse          # detach: Ctrl-b d     re-attach: tmux attach -t collapse
export PYTHONIOENCODING=utf-8 HF_HUB_DISABLE_SYMLINKS_WARNING=1
```

## Run, in order

Every command resumes after a crash and skips finished work. A finished run (`DONE` file) is never overwritten.

```bash
# Step 0: data check -> data/audit.md, data/handcheck_50.csv            (Gate 0: stop and read)
python src/audit.py                 # also writes data/clean.parquet, needed by everything below
# The fixed split (data/splits/) and data/word_counts.json are already in git: do NOT re-split.
# (src/split.py refuses to overwrite them; it is only for a fresh dataset.)
# lengths.max_target_len is already set to 16 from the audit.

# Step 1: pilot (2K examples) + timing, then baselines and G0           (Gate 1: stop and read)
python src/run.py pilot
python src/run.py baselines         # lead-1 and untuned BanglaT5-small
python src/run.py g0 --seed 1       # prints the Gate 1 verdict, writes results/gate1.json

# Step 2: the loop. Seed 1 first, look at it, then seeds 2 and 3
python src/run.py chain --seed 1    # G1..G5 + H_B
python src/evaluate.py collect      # results/summary.csv, results/per_article.csv
python src/run.py g0 --seed 2 && python src/run.py chain --seed 2
python src/run.py g0 --seed 3 && python src/run.py chain --seed 3

# Section 8
python src/run.py swap                    # 8b: part swaps (no training)
python src/run.py cure                    # 8c: 500/2000/4000 human pairs, from G5 vs from the original model
python src/run.py prevent --frac 0.1      # 8d (add --seed 2 / --seed 3 for the other seeds)
python src/run.py prevent --frac 0.2
python src/run.py human_only              # control for 8d: the same human pairs alone, equal training steps
python src/run.py sample                  # 8e, optional: top-p 0.95 in place of beam 4
python src/evaluate.py collect
python src/report.py                      # figures in results/plots/, numbers, and (with per_article.csv)
                                          # bootstrap intervals + category/length breakdowns
```

Findings so far: [report.md](report.md).

To log everything to a file as well as the screen: `python src/run.py chain --seed 1 2>&1 | tee -a logs/seed1.log`
(make `logs/` first). tqdm bars redraw in place on a terminal; in a log file they appear as lines.

## Human data last, and the English study

```bash
python src/last.py --seeds 1 2 3 && python src/last.py report        # Bangla, 5 rounds
python src/english.py prepare                                        # English: draw and check the articles
python src/english.py run --seeds 1 2 3 && python src/english.py report
python src/english.py run --checked && python src/checked.py judge && python src/checked.py report
python src/english.py run --full && python src/checked.py judge full && python src/checked.py report full
python src/side_effects.py
python src/bertscores.py
```

LLM judges, through OpenRouter. Put `OPENROUTER_API_KEY=...` into the file `.env` (ignored by git, never commit it):

```bash
pip install numpy pandas pyyaml requests tqdm
python src/llm_judge.py cost      # sends nothing
python src/llm_judge.py check     # texts with known answers
python src/llm_judge.py run && python src/llm_judge.py report
```

One round of the same loop with three LLMs, Llama 3.1 8B, Gemma 4 E4B and Qwen 3.8 27B (three trainings each; rules: [llm/plan.md](llm/plan.md); one GPU with 96 GB, 100 GB of disk):

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu128 && pip install -r llm/requirements.txt
python src/llm_loop.py setup && python src/llm_loop.py speed
python src/llm_loop.py run
```

Not in git, because they hold article text or are large: `data/clean.parquet`, `outputs/`, `xlsum_en/data/`, `xlsum_en/summaries/`, `human_eval/key.csv`. `bertscores.py` and `side_effects.py` need them. The judges need them too, or the one file that `python src/llm_judge.py pack` writes (`llm_judge/tasks.jsonl`, also not in git).

## Ruler experiment

```bash
python src/fix.py --seeds 1 2 3 --arms mix ruler human       # headlines, resumable
python src/fix_report.py                                     # planned test, results by round
COLLAPSE_DATASET=xlsum python src/fix.py --seeds 1 2 3       # XL-Sum, all arms
COLLAPSE_DATASET=xlsum python src/big.py base                # sarvam-1: G0 and its health check
```

## Second dataset: XL-Sum Bengali

**Read the warning in [report.md](report.md), section 9, before using these results.**

Hypotheses and rules, fixed before any result: [xlsum/plan.md](xlsum/plan.md). Everything is written under `xlsum/`,
so the headline study is never touched. The data downloads itself; no Kaggle login is needed.

```bash
python src/run_xlsum.py 1     # data, epoch tuning, baselines, G0 -> Gate 1: stop and read
python src/run_xlsum.py 2     # full loop x 3 seeds, swaps, repair, figures
```

To run a single step by hand, set `COLLAPSE_DATASET=xlsum` first (PowerShell: `$env:COLLAPSE_DATASET="xlsum"`).

## What you see while it runs

Training bar: loss (moving average) and learning rate. At the end of each epoch, validation on 500 val
articles shows a live bar with running means:

```
train runs/seed1/G0:  33%|███▎      | 625/1875 [04:10<08:20, loss=2.8811, lr=4.12e-04]
  val @625: 100%|██████████| 4/4 [00:21<00:00, R1=31.20, R2=14.85, RL=28.90, semsim=71.30, bertsc=74.02]
[val step 625] rouge1=31.20  rouge2=14.85  rougeL=28.90  labse=71.30  bertscore=74.02  <- best, saved best/
```
(numbers above are only an example of the format)

Test generation shows the same R1 / R2 / RL / semsim / bertsc bar over the 2,000 test articles.
`semsim` = LaBSE cosine; `bertsc` = BERTScore F1 (mBERT). BERTScore stays high even when facts are wrong:
never read it alone.

## Checkpoints: `best/` and `last/`

Every run saves both:

- `last/`: the model after the final step. **The loop uses this** (`chain.checkpoint: last` in config.yaml).
- `best/`: highest validation ROUGE-2, for inspection.

Plan section 3: picking the best checkpoint with human validation data leaks human signal into the
synthetic rounds and weakens any collapse you measure. Use `best` in the loop only as a recorded deviation.
Resume state lives in `ckpt/` and is deleted when the run finishes.

## Layout

```
config.yaml            frozen settings
src/                   audit, split, metrics, modeling, train, evaluate, run
data/splits/           article ids per pool (in git)
data/audit.md          Step 0 results (in git)
runs/seed1/G0..G5,H_B/ models (not in git: back up separately)
outputs/               every generated summary (not in git)
results/summary.csv    one row per run; results/timing.csv real job times
```

Back up `outputs/`, `results/` and `judge/` off the server after each seed (plan section 11), e.g.
`rsync -av server:knowledge-collapse-and-human-data-retrival/{outputs,results} ./backup/`.

## Not built yet

- LLM judge (plan section 7)
