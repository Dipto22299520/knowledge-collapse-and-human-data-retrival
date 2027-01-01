"""Human headlines last in every round, against mixing them in. Rules: last_plan.md

  python src/last.py --seeds 1 2 3     train the chains, write and score headlines for 5,000 new articles (resumable)
  python src/last.py report            apply the planned test
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from boost import HUMAN_STEPS
from common import DATASET, TRAIN_POOLS, load_clean, load_config, load_split, p, read_jsonl, timed
from evaluate import gen_to_file, score_run
from fix import FRAC, round_steps, top_opening
from fix_report import verdicts
from metrics import _rouge, bootstrap_ci
from run import model_path, pool_for_round
from train import train

SPLIT, N_NEW, SPLIT_SEED = "fresh", 5000, 20261231
ROUNDS = load_config()["chain"]["rounds"]
SHOW = ["copy3", "rouge2", "r2_precision", "r2_recall", "rougeL", "labse", "num_precision", "num_recall", "length", "loss_all"]
PLAIN = ("length", "loss_all")


def draw_new_articles():
    """Drawn once; never changed afterwards."""
    f = p("data", "splits", f"{SPLIT}.txt")
    if not f.exists():
        ids = np.random.RandomState(SPLIT_SEED).choice(sorted(load_split("reserve")), N_NEW, replace=False)
        f.write_text("\n".join(map(str, sorted(ids.tolist()))), encoding="utf-8")
    ids = set(load_split(SPLIT))
    assert len(ids) == N_NEW and ids <= set(load_split("reserve"))
    assert not any(ids & set(load_split(q)) for q in [*TRAIN_POOLS, "test", "val"])


def measure(arm, seed, rnd, run_dir):
    name = f"{SPLIT}_{arm}_s{seed}_G{rnd}"
    out = f"outputs/{SPLIT}/{name}.jsonl"
    gen_to_file(model_path(run_dir), SPLIT, out, desc=name)
    score_run(name, seed, rnd, out, model_dir=model_path(run_dir), pool=SPLIT)


def chain(seed):
    prev = f"runs/fix_base/seed{seed}"
    measure("base", seed, 0, prev)
    for k in range(1, ROUNDS + 1):
        pool = pool_for_round(k)
        syn = f"outputs/fix_base/seed{seed}_G0_on_{pool}.jsonl" if k == 1 else f"outputs/last/seed{seed}/G{k-1}_on_{pool}.jsonl"
        gen_to_file(model_path(prev), pool, syn, desc=f"s{seed} G{k-1} writes for pool {pool}")
        first, rd = f"runs/last/seed{seed}/G{k}_synthetic", f"runs/last/seed{seed}/G{k}"
        kw = dict(seed=seed, human_frac=FRAC, val_size=0)
        with timed(f"train {rd}"):
            train(first, pool, syn, synthetic_only=True, steps=round_steps() - HUMAN_STEPS, **kw)
            train(rd, pool, syn, human_only=True, steps=HUMAN_STEPS, init=model_path(first), **kw)
        measure("last", seed, k, rd)
        prev = rd
    for k in range(1, ROUNDS + 1):  # rounds 2 to 4 were added afterwards, for the figure
        measure("mix", seed, k, f"runs/fix_mix/seed{seed}/G{k}")


# ---------------------------------------------------------------- report

def closeness(job):
    gold, pred = job
    r = _rouge().score(gold, pred)["rouge2"] if pred.strip() else None
    return (r.precision, r.recall) if r else (0.0, 0.0)


def per_article(name, golds, ex):
    d = pd.read_csv(p("results", "per_article", f"{name}.csv")).pivot(index="article_id", columns="metric", values="value")
    out = {r["id"]: r["summary"] for r in read_jsonl(p("outputs", SPLIT, f"{name}.jsonl"))}
    pr = np.array(list(ex.map(closeness, [(golds[i], out[i]) for i in d.index], chunksize=250)))
    d["r2_precision"], d["r2_recall"] = pr[:, 0], pr[:, 1]
    return d, top_opening(list(out.values()))[1]


def reading(lower, no_worse, better):
    if not lower:
        return "The one-round result does not hold over the loop."
    if not no_worse:
        return "It lowers the copying but costs ROUGE-2."
    return ("Lowers the copying and keeps more ROUGE-2 than mixing over five rounds." if better
            else "Lowers the copying at no measured cost in ROUGE-2.")


def report(seeds):
    golds = load_clean().loc[load_split(SPLIT), "summary"].to_dict()
    cells = [("base", 0), *[("last", k) for k in range(1, ROUNDS + 1)], *[("mix", k) for k in range(1, ROUNDS + 1)]]
    with ProcessPoolExecutor(8) as ex:
        got = {(a, k, s): per_article(f"{SPLIT}_{a}_s{s}_G{k}", golds, ex) for a, k in cells for s in seeds}
    D = {c: v[0] for c, v in got.items()}
    T = pd.DataFrame([{"arm": a, "round": k, **{m: (1 if m in PLAIN else 100) * np.mean([D[a, k, s][m].mean() for s in seeds]) for m in SHOW},
                       "top_opening": 100 * np.mean([got[a, k, s][1] for s in seeds])} for a, k in cells])
    print(T.round(2).to_string(index=False))
    rows = []

    def against(a, b):
        print(f"\n{a[0]} G{a[1]} - {b[0]} G{b[1]}: per seed, then averaged over seeds")
        res = {}
        for m in SHOW:
            d = [(D[(*a, s)][m] - D[(*b, s)][m]) for s in seeds]
            each = [bootstrap_ci(x.to_numpy()) for x in d]
            pooled = bootstrap_ci(pd.concat(d, axis=1).mean(axis=1).to_numpy())
            res[m] = each, pooled
            c = 1 if m in PLAIN else 100
            print(f"  {m:13s} " + "  ".join(f"{c*u:+.2f} [{c*v:.2f}, {c*w:.2f}]" for u, v, w in [*each, pooled]))
            rows.extend({"a": f"{a[0]}_G{a[1]}", "b": f"{b[0]}_G{b[1]}", "metric": m, "seed": s, "diff": u, "lo": v, "hi": w}
                        for s, (u, v, w) in zip([*seeds, "all"], [*each, pooled]))
        return res

    main_test = against(("last", ROUNDS), ("mix", ROUNDS))
    against(("last", ROUNDS), ("base", 0))
    against(("mix", ROUNDS), ("base", 0))
    against(("last", ROUNDS), ("last", 1))
    against(("mix", ROUNDS), ("mix", 1))
    lower, no_worse = verdicts([(s, *x) for s, x in zip(seeds, main_test["copy3"][0])], [(s, *x) for s, x in zip(seeds, main_test["rouge2"][0])])
    each, pooled = main_test["rouge2"]
    better = all(x[0] > 0 for x in each) and pooled[1] > 0
    rise = float(T.loc[(T.arm == "last") & (T["round"] == ROUNDS), "copy3"].iloc[0] - T.loc[T.arm == "base", "copy3"].iloc[0])
    print(f"\ncopying lower: {lower}   ROUGE-2 no worse: {no_worse}   ROUGE-2 better: {better}\nReading: {reading(lower, no_worse, better)}"
          f"\nrise in copying G0 -> G5: {rise:+.2f} points -> may say {'stops' if rise <= 2 else 'reduces'}")
    T.to_csv(p("results", "last_rounds.csv"), index=False)
    pd.DataFrame(rows).to_csv(p("results", "last_comparisons.csv"), index=False)
    p("results", "last_verdict.json").write_text(json.dumps({"lower": lower, "no_worse": no_worse, "better": better, "rise": rise,
                                                             "reading": reading(lower, no_worse, better)}, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", nargs="?", default="run", choices=["run", "report"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    a = ap.parse_args()
    if DATASET:
        raise SystemExit("headlines only")
    if a.what == "report":
        return report(a.seeds)
    draw_new_articles()
    for s in a.seeds:
        chain(s)


if __name__ == "__main__":
    main()
