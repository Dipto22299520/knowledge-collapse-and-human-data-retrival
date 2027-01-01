"""Small trial: how to get more out of the same 2,000 human headlines. Rules: boost_plan.md

  python src/boost.py --seeds 1 2 3     train and score every version of round 5 (resumable)
  python src/boost.py report            apply the selection rule
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from common import DATASET, load_clean, load_split, p, read_jsonl, timed, words
from evaluate import gen_to_file, score_run
from fix import FRAC, round_steps
from metrics import _rouge, bootstrap_ci
from run import model_path, pool_for_round
from train import train

ROUND = 5
HUMAN_STEPS = 189  # 3 epochs of 2,000 pairs
WEIGHTS = {"weight3": 3.0, "weight9": 9.0}
CONTRAST = {"contrast_b0.1": 0.1, "contrast_b0.3": 0.3}
VERSIONS = [*WEIGHTS, "last", *CONTRAST]
SHOW = ["copy3", "rouge2", "r2_precision", "r2_recall", "rougeL", "labse", "num_precision", "num_recall", "length", "not_in_article"]


def score(version, model_dir, seed):
    name = f"boost_{version}_s{seed}"
    out = f"outputs/boost/{name}_val.jsonl"
    gen_to_file(model_dir, "val", out, desc=f"val {name}")
    score_run(name, seed, ROUND, out, model_dir=model_dir, pool="val")


def trial(seed):
    pool = pool_for_round(ROUND)
    syn = f"outputs/fix_mix/seed{seed}/G{ROUND-1}_on_{pool}.jsonl"
    rd = lambda v: f"runs/boost/seed{seed}/{v}"

    def fit(v, **kw):
        with timed(f"train {rd(v)}"):
            train(rd(v), pool, syn, seed=seed, human_frac=FRAC, val_size=0, **kw)

    score("G0", model_path(f"runs/fix_base/seed{seed}"), seed)
    score("mix", model_path(f"runs/fix_mix/seed{seed}/G{ROUND}"), seed)
    fit("synthetic", synthetic_only=True, steps=round_steps() - HUMAN_STEPS)
    second = dict(human_only=True, steps=HUMAN_STEPS, init=model_path(rd("synthetic")))
    fit("last", **second)
    score("last", model_path(rd("last")), seed)
    for v, beta in CONTRAST.items():
        fit(v, **second, contrast_beta=beta)
        score(v, model_path(rd(v)), seed)
    for v, w in WEIGHTS.items():
        fit(v, human_weight=w)
        score(v, model_path(rd(v)), seed)


def per_article(version, seed, golds, articles):
    f = p("results", "per_article", f"boost_{version}_s{seed}.csv")
    if not f.exists():
        return None
    d = pd.read_csv(f).pivot(index="article_id", columns="metric", values="value")
    out = {r["id"]: r["summary"] for r in read_jsonl(p("outputs", "boost", f"boost_{version}_s{seed}_val.jsonl"))}
    r2 = {i: _rouge().score(golds[i], out[i])["rouge2"] for i in d.index}
    d["r2_precision"] = [r2[i].precision for i in d.index]
    d["r2_recall"] = [r2[i].recall for i in d.index]
    d["not_in_article"] = [new_words(out[i], articles[i]) for i in d.index]
    return d


def new_words(summary, article_words):
    w = words(summary)
    return float(np.mean([x not in article_words for x in w])) if w else np.nan


def qualifies(copy_diff, r2_diff, invented, human_invented):
    """The three conditions of boost_plan.md. Differences are version - mix, one value per seed, in points."""
    return bool(np.all(np.array(copy_diff) < 0) and np.sum(np.array(r2_diff) > 0) >= 2
                and np.mean(r2_diff) >= 0.3 and invented <= human_invented)


def winner(table):
    """table: {version: (mean ROUGE-2, mean copying)} of the versions that qualify, in points."""
    if not table:
        return None
    best = max(r for r, _ in table.values())
    near = {v: c for v, (r, c) in table.items() if r >= best - 0.2}
    return min(near, key=near.get)


def report(seeds):
    df, ids = load_clean(), load_split("val")
    golds = df.loc[ids, "summary"].to_dict()
    articles = {i: set(words(t)) for i, t in df.loc[ids, "text"].items()}
    human_new = 100 * np.nanmean([new_words(golds[i], articles[i]) for i in ids])
    D = {(v, s): per_article(v, s, golds, articles) for v in ["G0", "mix", *VERSIONS] for s in seeds}
    missing = [k for k, d in D.items() if d is None]
    if missing:
        raise SystemExit(f"not finished: {missing}")
    scale = lambda m: 1 if m == "length" else 100
    T = pd.DataFrame({v: {m: scale(m) * np.mean([D[v, s][m].mean() for s in seeds]) for m in SHOW}
                      for v in ["G0", "mix", *VERSIONS]}).T
    print(T.round(2).to_string())
    print(f"\nhuman headlines: {human_new:.2f}% of words not in the article\n\nagainst mix, per seed (95% interval)")
    ok, rows = {}, []
    for v in VERSIONS:
        res = {}
        for m in SHOW:
            res[m] = [bootstrap_ci((D[v, s][m] - D["mix", s][m]).to_numpy()) for s in seeds]
            rows += [{"version": v, "metric": m, "seed": s, "diff": a, "lo": b, "hi": c} for s, (a, b, c) in zip(seeds, res[m])]
        q = qualifies(*[[100 * r[0] for r in res[m]] for m in ("copy3", "rouge2")], T.at[v, "not_in_article"], human_new)
        if q:
            ok[v] = (T.at[v, "rouge2"], T.at[v, "copy3"])
        print(f"{v:14s} qualifies: {q}")
        for m in ("copy3", "rouge2", "r2_recall"):
            print(f"   {m:10s} " + "  ".join(f"{100*a:+.2f} [{100*b:.2f}, {100*c:.2f}]" for a, b, c in res[m]))
    print(f"\nwinner by the rule: {winner(ok)}")
    T.to_csv(p("results", "boost_trial.csv"))
    pd.DataFrame(rows).to_csv(p("results", "boost_trial_diffs.csv"), index=False)
    p("results", "boost_trial.json").write_text(json.dumps({"winner": winner(ok), "qualify": list(ok), "seeds": seeds}, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", nargs="?", default="trial", choices=["trial", "report"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    a = ap.parse_args()
    if DATASET:
        raise SystemExit("headlines only")
    if a.what == "report":
        return report(a.seeds)
    for s in a.seeds:
        trial(s)


if __name__ == "__main__":
    main()
