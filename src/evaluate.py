"""Generate to file (resumable) and score outputs against HUMAN summaries.

per-article rows -> results/per_article/<run>.csv (long format:
  run, seed, round, article_id, category, metric, value)
system rows      -> results/system/<run>.json
`python src/evaluate.py collect` merges them into results/per_article.csv and results/summary.csv
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm

from common import content_words, load_clean, load_config, load_split, p, read_jsonl, timed, write_jsonl
from metrics import PER_ARTICLE, Semantic, score_one, system_metrics, word_group
from modeling import LiveScorer, article_ids, generate, load_model, max_target_len, tokenizer

cfg = load_config()


def gen_to_file(model_dir, pool: str, out: str, decode="beam", desc=None, live_metrics=False, model=None):
    """Generate summaries for every article in a pool into a jsonl. Resumes; never overwrites a finished file."""
    out = p(out)
    done_flag = out.with_suffix(".done")
    if done_flag.exists():
        print(f"{out.name} done, skipping"); return out
    ids = load_split(pool)
    have = {r["id"] for r in read_jsonl(out)} if out.exists() else set()
    todo = [i for i in ids if i not in have]
    if todo:
        torch.cuda.empty_cache()  # training leaves cached memory; generation would spill into slow shared memory
        m = model or load_model(model_dir)
        live = None
        if live_metrics:
            golds = dict(zip(todo, load_clean().loc[todo, "summary"].tolist()))
            live = LiveScorer(golds, Semantic())
        out.parent.mkdir(parents=True, exist_ok=True)
        with timed(f"generate {out.relative_to(p())}", n=len(todo), decode=decode):
            generate(m, todo, desc=desc or f"gen {out.stem}", decode=decode, live=live,
                     on_batch=lambda b, t: write_jsonl(out, [{"id": i, "summary": s} for i, s in zip(b, t)], mode="a"))
    got = {r["id"] for r in read_jsonl(out)}
    assert set(ids) <= got, f"{out}: missing {len(set(ids) - got)} ids"
    done_flag.write_text("ok")
    return out


@torch.no_grad()
def gold_loss(model, ids) -> dict[int, dict]:
    """'Hidden knowledge': per-article NLL of the HUMAN summary, overall and by word group."""
    tok = tokenizer()
    df = load_clean()
    golds = df.loc[ids, "summary"].tolist()
    src = article_ids(ids)
    tgt = tok(golds, max_length=max_target_len(), truncation=True).input_ids
    model.eval()
    res = {}
    bs = 64
    for s in tqdm(range(0, len(ids), bs), desc="gold loss", leave=False, dynamic_ncols=True):
        bx, by = src[s : s + bs], tgt[s : s + bs]
        L, T = max(map(len, bx)), max(map(len, by))
        x = torch.full((len(bx), L), tok.pad_token_id); a = torch.zeros_like(x)
        y = torch.full((len(by), T), -100)
        for j, (u, v) in enumerate(zip(bx, by)):
            x[j, : len(u)] = torch.tensor(u); a[j, : len(u)] = 1; y[j, : len(v)] = torch.tensor(v)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(input_ids=x.cuda(), attention_mask=a.cuda(), labels=y.cuda()).logits.float()
        nll = torch.nn.functional.cross_entropy(logits.transpose(1, 2), y.cuda(), reduction="none", ignore_index=-100).cpu().numpy()
        for j, v in enumerate(by):
            pieces = tok.convert_ids_to_tokens(v)
            groups, cur = [], []
            for k, pc in enumerate(pieces):  # group token positions into words
                if pc.startswith("▁") or k == 0 or pc == tok.eos_token:
                    if cur: groups.append(cur)
                    cur = [k]
                else:
                    cur.append(k)
            if cur: groups.append(cur)
            per = {"rare": [], "medium": [], "common": []}
            for gpos in groups:
                w = "".join(pieces[k] for k in gpos).replace("▁", "")
                cw = content_words(w)
                if cw:  # per-WORD loss (sum over its pieces): per-token averaging would flatter rare, many-piece words
                    per[word_group(cw[0])].append(float(nll[j, gpos].sum()))
            row = {"loss_all": float(nll[j, : len(v)].mean())}
            for gname, vals in per.items():
                row[f"loss_{gname}"] = float(np.mean(vals)) if vals else np.nan
            res[ids[s + j]] = row
    return res


def score_run(run: str, seed, rnd, outputs: str, model_dir=None, semantic=True, pool="test"):
    """Score an outputs jsonl on the test set. model_dir enables the gold-loss metrics."""
    dest = p("results", "per_article", f"{run}.csv")
    if dest.exists():
        print(f"{dest.name} exists, skipping"); return
    ids = load_split(pool)
    df = load_clean()
    pred = {r["id"]: r["summary"] for r in read_jsonl(p(outputs))}
    preds = [pred.get(i, "") for i in ids]
    golds = df.loc[ids, "summary"].tolist()
    arts = df.loc[ids, "text"].tolist()
    cats = df.loc[ids, "category"].tolist()
    torch.cuda.empty_cache()
    with timed(f"score {run}"):
        rows = [score_one(pr, g, a) for pr, g, a in tqdm(zip(preds, golds, arts), total=len(ids), desc=f"score {run}", dynamic_ncols=True)]
        if semantic:
            sem = Semantic()
            sc = {"labse": [], "bertscore": []}
            for s in tqdm(range(0, len(ids), 256), desc="semantic", leave=False):
                r = sem.score(preds[s : s + 256], golds[s : s + 256])
                sc["labse"] += r["labse"]; sc["bertscore"] += r["bertscore"]
            for k in sc:
                for row, v in zip(rows, sc[k]):
                    row[k] = v
        if model_dir:
            gl = gold_loss(load_model(model_dir), ids)
            for i, row in zip(ids, rows):
                row.update(gl[i])
    long = []
    for i, c, row in zip(ids, cats, rows):
        for k, v in row.items():
            long.append((run, seed, rnd, i, c, k, v))
    dest.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(long, columns=["run", "seed", "round", "article_id", "category", "metric", "value"]).to_csv(dest, index=False)
    sysm = system_metrics(preds)
    means = pd.DataFrame(rows).mean(numeric_only=True).to_dict()
    sysm.update({f"mean_{k}": v for k, v in means.items()})
    sysm.update({"run": run, "seed": seed, "round": rnd})
    (p("results", "system")).mkdir(parents=True, exist_ok=True)
    p("results", "system", f"{run}.json").write_text(json.dumps(sysm, indent=2), encoding="utf-8")
    keys = ["mean_rouge1", "mean_rouge2", "mean_rougeL", "mean_labse", "mean_bertscore", "mean_recall_rare"]
    print(f"[{run}] " + "  ".join(f"{k[5:]}={100*sysm[k]:.2f}" for k in keys if k in sysm))


def collect():
    files = sorted(p("results", "per_article").glob("*.csv"))
    if files:
        pd.concat([pd.read_csv(f) for f in files]).to_csv(p("results", "per_article.csv"), index=False)
    sysf = sorted(p("results", "system").glob("*.json"))
    if sysf:
        s = pd.DataFrame([json.loads(f.read_text(encoding="utf-8")) for f in sysf])
        cols = ["run", "seed", "round"] + [c for c in s.columns if c not in ("run", "seed", "round")]
        s[cols].to_csv(p("results", "summary.csv"), index=False)
        print(s[[c for c in ["run", "mean_rouge1", "mean_rouge2", "mean_rougeL", "mean_labse", "mean_bertscore",
                             "mean_recall_rare", "distinct2"] if c in s.columns]].round(4).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["collect"])
    a = ap.parse_args()
    collect()
