"""Human data last, but checked first: the planned tests. Rules: xlsum_en/checked_plan.md and xlsum_en/full_plan.md

  python src/english.py run --checked   trains the models (after the first English study)
  python src/checked.py judge           the independent judge, on the GPU, about 30 seconds per model
  python src/checked.py report          the planned tests -> xlsum_en/results/checked_*.csv, checked_verdict.json
  python src/english.py run --full      the same with 2,000 checked summaries; then judge full, report full -> full_*
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import english as E
import side_effects as S

SEEDS = (1, 2, 3)
JUDGE = ("MoritzLaurer/DeBERTa-v3-base-mnli-fever-docnli-ling-2c", "eff31bcd5e3d26a4246264878a14e937cc5d7fc0")
JUDGED = [("G0", 0), ("main", 5), *[(a, k) for a in ("mix", "last", "checked") for k in (1, 5)], ("half", 1)]
PAIRS = {"checked": [("checked", 5, "last", 5), ("checked", 5, "mix", 5), ("checked", 5, "G0", 0), ("checked", 1, "half", 1), ("checked", 1, "last", 1),
                     ("half", 1, "last", 1)],
         "full": [("full", 5, "last", 5), ("full", 5, "mix", 5), ("full", 5, "checked", 5), ("full", 5, "G0", 0), ("full", 1, "last", 1), ("full", 1, "checked", 1)]}
SHOW = ["bad_number", "word_number", "any_number", "bad_name", "copy3", "rouge2", "r2_precision", "r2_recall", "labse", "length", "stuck", "stock", "new_words", "loss", "judge"]


def judged(study):
    return JUDGED + ([("full", 1), ("full", 5)] if study == "full" else [])


def judge(study="checked"):
    """Mean probability that the article supports the summary, one file per model."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(JUDGE[0], revision=JUDGE[1])
    model = AutoModelForSequenceClassification.from_pretrained(JUDGE[0], revision=JUDGE[1]).float().cuda().eval()
    assert model.config.id2label[0] == "entailment"
    article, human = S.texts("english")
    jobs = {"human": human, **{E.name_of(a, s, k): None for a, k in judged(study) for s in SEEDS}}
    for name, d in jobs.items():
        dest = E.out("judge", f"{name}.csv")
        if dest.exists():
            continue
        d = d or E.read_summaries(E.out("summaries", f"{name}_test.jsonl"))
        ids, got = sorted(d, key=lambda i: -len(article[i])), []
        for n in range(0, len(ids), 64):
            part = ids[n : n + 64]
            t = tok([article[i] for i in part], [d[i] for i in part], truncation="only_first", max_length=512, padding=True, return_tensors="pt").to("cuda")
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                got += torch.softmax(model(**t).logits.float(), -1)[:, 0].tolist()
        E.write(dest, pd.Series(got, index=pd.Index(ids, name="id"), name="judge").sort_index().to_csv())
        print(f"{name:16s} {100 * np.mean(got):.1f}", flush=True)


def no_worse(rows):
    return bool(np.mean([r[0] for r in rows]) >= 0 and not any(r[2] < 0 for r in rows))


def verdicts(res, bad_checked, bad_g0):
    """res: comparison -> metric -> (mean, lo, hi) per seed, as shares. bad_*: percent of summaries with a new number."""
    v = {"C1 invents less than last": E.changed(res["checked G5 - last G5"]["bad_number"], -1),
         "C2 copies less than mixing": E.changed(res["checked G5 - mix G5"]["copy3"], -1),
         "C2 ROUGE-2 no worse than mixing": no_worse(res["checked G5 - mix G5"]["rouge2"]),
         "C3 ROUGE-2 no worse than last": no_worse(res["checked G5 - last G5"]["rouge2"]),
         "C4 the independent judge agrees": E.changed(res["checked G5 - last G5"]["judge"], 1),
         "C5 the check, not the smaller set": E.changed(res["checked G1 - half G1"]["bad_number"], -1)}
    v["the check works"] = all(v[k] for k in list(v)[:3])
    v["it undoes the invention"] = bool(v["the check works"] and bad_checked <= bad_g0 + 1)
    return v


def verdicts_full(res):
    better = lambda r, pooled: bool(all(x[0] > 0 for x in r) and pooled[1] > 0)
    v = {"F1 ROUGE-2 no worse than last": no_worse(res["full G5 - last G5"]["rouge2"]),
         "F2 invents less than last": E.changed(res["full G5 - last G5"]["bad_number"], -1),
         "F3 copies less than mixing": E.changed(res["full G5 - mix G5"]["copy3"], -1),
         "F4 ROUGE-2 better than the small checked set": better(res["full G5 - checked G5"]["rouge2"], res["full G5 - checked G5"]["rouge2 pooled"]),
         "F5 the independent judge agrees": E.changed(res["full G5 - last G5"]["judge"], 1)}
    v["checking is free at equal size"] = all(v[k] for k in list(v)[:3])
    return v


def load(job):
    a, s, k = job
    _, d, extra = S.measure(("english", a, s, k, E.out("summaries", f"{E.name_of(a, s, k)}_test.jsonl")))
    d = d.join(pd.read_csv(E.out("scores", f"{E.name_of(a, s, k)}.csv")).set_index("id"))
    f = E.out("judge", f"{E.name_of(a, s, k)}.csv")
    d["judge"] = pd.read_csv(f).set_index("id").judge if f.exists() else np.nan
    return job, d, extra


def report(study="checked"):
    cells = [("G0", 0), *[(a, k) for a in ("mix", "last", "checked") for k in range(1, 6)], ("half", 1)]
    cells += [("full", k) for k in range(1, 6)] if study == "full" else []
    missing = [E.name_of(a, s, k) for a, k in cells for s in SEEDS if not E.finished(s, a, k)]
    missing += [f"judge {E.name_of(a, s, k)}" for a, k in judged(study) for s in SEEDS if not E.out("judge", f"{E.name_of(a, s, k)}.csv").exists()]
    if missing:
        raise SystemExit(f"no verdict yet, missing: {missing}")
    with ProcessPoolExecutor(6) as ex:
        got = {job: (d, x) for job, d, x in ex.map(load, [(a, s, k) for a, k in cells for s in SEEDS])}
    pct = lambda m, v: v if m in ("length", "loss") else 100 * v
    T = pd.DataFrame([{"arm": a, "round": k, "seed": s, **{m: pct(m, d[m].mean()) for m in SHOW}, "distinct2": 100 * x["distinct2"],
                       "distinct2_equal": 100 * x["distinct2_equal"]} for (a, s, k), (d, x) in got.items()])
    T.to_csv(E.out("results", f"{study}_rounds.csv"), index=False)
    mean = T.drop(columns="seed").groupby(["arm", "round"], sort=False).mean()
    print(mean.round(1).to_string())
    res, rows = {}, []
    for a, i, b, j in PAIRS[study]:
        key = f"{a} G{i} - {b} G{j}".replace("G0 G0", "G0")
        res[key] = {}
        print(f"\n{key}: per seed | all seeds")
        for m in SHOW:
            d = [got[a, s, i][0][m] - got[b, s, j][0][m] for s in SEEDS]
            if all(x.isna().all() for x in d):
                continue
            each, pooled = [E.interval(x) for x in d], E.interval(pd.concat(d, axis=1).mean(axis=1))
            res[key][m], res[key][f"{m} pooled"] = each, pooled
            print(f"  {m:13s} " + "  ".join(f"{pct(m, u):+.2f} [{pct(m, v):.2f}, {pct(m, w):.2f}]" for u, v, w in [*each, pooled]))
            rows += [{"comparison": key, "metric": m, "seed": s, "diff": u, "lo": v, "hi": w} for s, (u, v, w) in zip([*SEEDS, "all"], [*each, pooled])]
    pd.DataFrame(rows).to_csv(E.out("results", f"{study}_comparisons.csv"), index=False)
    v = verdicts_full(res) if study == "full" else verdicts(res, mean.loc[("checked", 5), "bad_number"], mean.loc[("G0", 0), "bad_number"])
    E.write(E.out("results", f"{study}_verdict.json"), json.dumps(v, indent=2))
    print()
    for k, x in v.items():
        print(f"{'YES' if x else 'no ':4s} {k}")
    return v


if __name__ == "__main__":
    {"judge": judge, "report": report}[sys.argv[1]](*sys.argv[2:])
