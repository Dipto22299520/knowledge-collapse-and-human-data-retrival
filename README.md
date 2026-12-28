# Knowledge collapse in a Bangla summarizer: POC

Does BanglaT5-small get worse when each new model trains on the previous model's summaries?
How much fresh human data repairs it? The full design is in [plan.md](plan.md).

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

## Second dataset: XL-Sum Bengali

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

- LLM judge + 50-item human check (section 7)
