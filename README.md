# Knowledge collapse in a Bangla summarizer

What happens when a summarizer is trained on its own summaries, round after round? Does mixing in human data stop the damage?

## Status, 30 December 2026

### Setup in short

A model is trained on human summaries (G0). It writes summaries for new articles, and the next model trains on those, for five rounds (G1 to G5). Articles are always human-written; only the summaries become synthetic. Every round starts again from the original pretrained model. Main setup: BanglaT5-small (60M parameters), Bangla news headlines, 20,000 training pairs per round, 2,000 test articles, 3 seeds.

### What we found on headlines

Round 5, mean of 3 seeds:

| | Before the loop (G0) | No human data | 10% human per round | 20% human per round |
|---|---|---|---|---|
| ROUGE-2 | 25.24 | 22.65 | 23.18 | 23.40 |
| Summary 3-grams copied from the article (humans: 24%) | 45.7% | 59.6% | 61.1% | 60.8% |
| Loss on human headlines (nats per token, lower is better) | 1.80 | 4.04 | 2.88 | 2.52 |

1. **The loop damages the model.** ROUGE-2 falls from G1 to G5 in every seed, and the model copies more each round.
2. **Human data repairs one kind of damage and not another.** It protects likelihood well and ROUGE-2 only a little (not a firm result), and it does not reduce copying at all.
3. **The copying drift sits mostly in the encoder** (part swaps between rounds; descriptive).

### Can the copying be stopped? The "ruler"

Same 10% human data, used differently: sample 16 candidate summaries per article, then keep one whose copying matches the human summaries, preferring the candidate that agrees most with the others. The rules were fixed first in [fix_plan.md](fix_plan.md). **Success needs less copying and no loss of ROUGE-2.**

Headlines, round 5, mean of seeds 1 and 2 (seed 3 is still running):

| | Copied 3-grams | ROUGE-2 | ROUGE-L | LaBSE |
|---|---|---|---|---|
| Before the loop | 45.9% | 25.25 | 40.51 | 67.5 |
| Usual mixing, 10% human | 60.5% | **23.34** | 38.08 | 65.3 |
| Ruler, 10% human | **38.5%** | 22.37 | 38.07 | 65.7 |

- **The ruler has failed its planned test.** Its ROUGE-2 is below usual mixing by 1.24 in seed 1 (95% interval −2.04 to −0.51) and 0.71 in seed 2 (−1.45 to 0.07). One seed clearly below is a fail, whatever seed 3 shows.
- **What it suggests:** with copying held below its starting level, quality scores still fall about as much. Copying may be a symptom of the collapse and not its cause. We noticed this after seeing the results, so it is a lead, not a tested claim.

### What went wrong

- **XL-Sum Bengali is not a sound second dataset here.** The loop met our fixed rule on it, but the models were faulty before the loop: about 91% of their summaries open with a form of "বাংলাদেশ", against 23% for humans. Training three times longer did not fix it, and the cause is unknown. The scores did not show it; reading outputs did. Details: [report.md, section 9](report.md).
- **Our first planned fix failed on XL-Sum.** It combined the ruler with letting only human examples update the encoder. The ruler alone passed there, which is why it was retested on headlines. Plan: [xlsum/fix_plan.md](xlsum/fix_plan.md).

### Known weaknesses

- One small model and one sound dataset, both Bangla.
- Closest prior work: [Guo et al. (2024)](https://arxiv.org/abs/2311.09807) ran a similar loop on English summarization, measured diversity, and found that 10% human data helped little.
- ROUGE is coarse on headlines of about 7 words. There are no human ratings yet.

### In progress

| Step | State |
|---|---|
| Ruler on headlines, seed 3 | running |
| Blind rating by two Bangla readers, 80 articles ([rules](human_eval/plan.md)) | sheets built, not yet rated |
| The loop on sarvam-1, 2.5B parameters, decoder-only, 1 seed ([rules](xlsum/big_plan.md)) | code tested on a tiny model, not yet run |

### Where to look

| | |
|---|---|
| Full report, with intervals and related work | [report.md](report.md) |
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
