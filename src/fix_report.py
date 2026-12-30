"""Apply the fixed test in fix_plan.md / xlsum/fix_plan.md to the finished fix runs. Safe while seeds are missing.

  python src/fix_report.py                            headlines
  COLLAPSE_DATASET=xlsum python src/fix_report.py     -> results/fix_comparisons.csv, results/fix_rounds.csv
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from common import load_clean, load_config, load_split, p, read_jsonl, words
from fix import top_opening
from metrics import bootstrap_ci

METRICS = ["copy3", "rouge2", "rougeL", "labse", "bertscore", "num_precision", "length", "loss_all"]
EXTRA = ["distinct2", "top_opening", "words_not_in_article"]
SEEDS = load_config()["chain"]["seeds"]
PAIRS = [(a, "mix") for a in ("both", "ruler", "encoder", "pick", "sample")] + [
    ("ruler", "pick"), ("ruler", "sample"), ("both", "ruler"), ("both", "encoder"), ("both", "human"), ("ruler", "human"), ("mix", "human"),
    ("ruler", "base"), ("mix", "base")]


def per_article(run):
    f = p("results", "per_article", f"{run}.csv")
    return pd.read_csv(f).pivot(index="article_id", columns="metric", values="value") if f.exists() else None


def final_run(arm, s):
    return f"fix_{arm}_s{s}" if arm in ("human", "base") else f"fix_{arm}_s{s}_G5"


def side_effects(arm, s, rnd, articles):
    """Repeated openings, and summary words that do not occur in the article (paraphrase or invention)."""
    f = p("outputs", f"fix_{arm}", f"fix_{arm}_s{s}_test.jsonl" if arm in ("human", "base") else f"seed{s}/G{rnd}_test.jsonl")
    if not f.exists():
        return {}
    rows = read_jsonl(f)
    new = [np.mean([w not in articles[r["id"]] for w in words(r["summary"])]) for r in rows if words(r["summary"])]
    return {"top_opening": top_opening([r["summary"] for r in rows])[1], "words_not_in_article": float(np.mean(new))}


def compare(a, b, metric):
    """Per seed: mean paired difference a - b over test articles, with a 95% bootstrap interval."""
    rows = []
    for s in SEEDS:
        x, y = per_article(final_run(a, s)), per_article(final_run(b, s))
        if x is None or y is None:
            continue
        d = (x[metric] - y[metric]).dropna().to_numpy()
        _, lo, hi = bootstrap_ci(d)
        rows.append((s, d.mean(), lo, hi))
    return rows


def verdicts(copy_rows, r2_rows):
    """The two conditions of the plan. Only meaningful with all seeds."""
    d = np.array([r[1] for r in copy_rows])
    lower = bool((d < 0).all() and abs(d.mean()) > 2 * (d.max() - d.min()) and all(r[3] < 0 for r in copy_rows))
    no_worse = bool(np.mean([r[1] for r in r2_rows]) >= 0 and not any(r[3] < 0 for r in r2_rows))
    return lower, no_worse


def main():
    test = load_split("test")
    articles = {i: set(words(t)) for i, t in load_clean().loc[test, "text"].items()}
    rounds = []
    for f in sorted(p("results", "system").glob("fix_*.json")):
        j = json.loads(f.read_text(encoding="utf-8"))
        arm = j["run"].split("_")[1]
        rounds.append({"arm": arm, "seed": j["seed"], "round": j["round"],
                       **{m: j.get(f"mean_{m}") for m in METRICS}, "distinct2": j["distinct2"], "vocab": j["vocab_size"],
                       **side_effects(arm, j["seed"], j["round"], articles)})
    if not rounds:
        raise SystemExit("no fix runs scored yet")
    R = pd.DataFrame(rounds)
    R.to_csv(p("results", "fix_rounds.csv"), index=False)
    show = R.groupby(["arm", "round"])[METRICS + EXTRA].mean()
    show["seeds"] = R.groupby(["arm", "round"]).size()
    scale = [m for m in METRICS if m not in ("length", "loss_all")] + EXTRA
    show[scale] *= 100
    print(show.round(2).to_string())

    out = []
    for a, b in PAIRS:
        res = {m: compare(a, b, m) for m in METRICS}
        n = len(res["copy3"])
        if not n:
            continue
        for m, rows in res.items():
            out += [{"arm": a, "against": b, "metric": m, "seed": s, "diff": d, "lo": lo, "hi": hi} for s, d, lo, hi in rows]
        text = f"\n{a} - {b} ({n} seed{'s' * (n > 1)})"
        for m in ("copy3", "rouge2"):
            text += f"\n  {m}: " + "  ".join(f"{100*d:+.2f} [{100*lo:.2f}, {100*hi:.2f}]" for _, d, lo, hi in res[m])
        if n == len(SEEDS):
            lower, no_worse = verdicts(res["copy3"], res["rouge2"])
            text += f"\n  copying lower: {lower}   ROUGE-2 no worse: {no_worse}"
        else:
            text += "\n  no verdict until all seeds are done"
        print(text)
    pd.DataFrame(out).to_csv(p("results", "fix_comparisons.csv"), index=False)


if __name__ == "__main__":
    main()
