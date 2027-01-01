"""Is the ROUGE-2 drop a real loss or only longer headlines? Rules: length_plan.md

  python src/length.py check     compare the cut-off count with raw tokens (short GPU job)
  python src/length.py           precision, recall and cut-offs by round
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from common import load_clean, load_split, normalize_text, p, read_jsonl
from metrics import _rouge, bootstrap_ci
from modeling import article_ids, gen_kwargs, load_model, max_target_len, tokenizer

SEEDS, KINDS = (1, 2, 3), ("rouge1", "rouge2", "rougeL")


def prf(job):
    gold, pred = job
    if not pred.strip():
        return [0.0] * 9
    r = _rouge().score(gold, pred)
    return [v for k in KINDS for v in (r[k].precision, r[k].recall, r[k].fmeasure)]


def cut_share(texts):
    """Headlines that hit the limit: more tokens than fit together with the end mark."""
    return float(np.mean([len(x) > max_target_len() for x in tokenizer()(texts).input_ids]))


def three_conditions(rows):
    """plan.md section 9 for a drop. rows: (mean, lo, hi) per seed."""
    d = np.array([r[0] for r in rows])
    return bool((d < 0).all() and abs(d.mean()) > 2 * (d.max() - d.min()) and all(r[2] < 0 for r in rows))


def outputs_file(arm, s, k):
    return p("outputs", "fix_base", f"fix_base_s{s}_test.jsonl") if k == 0 else p("outputs", f"fix_{arm}", f"seed{s}", f"G{k}_test.jsonl")


def pool_file(arm, s, k):
    pool = "B" if k % 2 == 0 else "A"
    end = "_ruler" if arm == "ruler" else ""
    return (p("outputs", "fix_base", f"seed{s}_G0_on_B{end}.jsonl") if k == 0
            else p("outputs", f"fix_{arm}", f"seed{s}", f"G{k}_on_{pool}{end}.jsonl"))


def check():
    import torch
    from transformers import set_seed
    set_seed(0)
    ids = load_split("val")
    tok, m = tokenizer(), load_model(str(p("runs/fix_mix/seed1/G5/last"))).eval()
    raw, again = [], []
    for s in range(0, len(ids), 128):
        e = article_ids(ids[s : s + 128])
        L = max(map(len, e))
        x = torch.tensor([v + [tok.pad_token_id] * (L - len(v)) for v in e]).cuda()
        a = torch.tensor([[1] * len(v) + [0] * (L - len(v)) for v in e]).cuda()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            y = m.generate(input_ids=x, attention_mask=a, **gen_kwargs())
        raw += [tok.eos_token_id not in r for r in y.tolist()]
        again += [len(v) > max_target_len() for v in tok([normalize_text(t) for t in tok.batch_decode(y, skip_special_tokens=True)]).input_ids]
    raw, again = np.array(raw), np.array(again)
    print(f"cut by raw tokens {100*raw.mean():.2f}%  by re-tokenizing {100*again.mean():.2f}%  same answer {100*(raw == again).mean():.2f}% of {len(raw)}")


def main():
    ids = load_split("test")
    golds = load_clean().loc[ids, "summary"].to_dict()
    names = [f"{k}_{x}" for k in KINDS for x in ("precision", "recall", "f1")]
    S, rows = {}, []
    with ProcessPoolExecutor(8) as ex:
        for arm in ("mix", "ruler"):
            for s in SEEDS:
                for k in range(6):
                    if k == 0 and ("mix", s, 0) in S:
                        S[arm, s, 0] = S["mix", s, 0]
                        continue
                    out = {r["id"]: r["summary"] for r in read_jsonl(outputs_file(arm, s, k))}
                    d = pd.DataFrame(list(ex.map(prf, [(golds[i], out[i]) for i in ids], chunksize=100)), index=ids, columns=names)
                    run = f"fix_base_s{s}" if k == 0 else f"fix_{arm}_s{s}_G{k}"
                    old = pd.read_csv(p("results", "per_article", f"{run}.csv")).pivot(index="article_id", columns="metric", values="value")
                    assert np.allclose(d["rouge2_f1"], old.loc[ids, "rouge2"], atol=1e-9)  # same scores as the study
                    for m in ("labse", "num_recall", "length"):
                        d[m] = old.loc[ids, m]
                    d["cut"] = [float(len(x) > max_target_len()) for x in tokenizer()([out[i] for i in ids]).input_ids]
                    S[arm, s, k] = d
    for (arm, s, k), d in S.items():
        row = {"arm": arm, "seed": s, "round": k, **d.mean().to_dict()}
        if k < 5:
            row["cut_in_training_pool"] = cut_share([r["summary"] for r in read_jsonl(pool_file(arm, s, k))])
        rows.append(row)
    R = pd.DataFrame(rows)
    R.to_csv(p("results", "length_rounds.csv"), index=False)
    M = R.groupby(["arm", "round"]).mean().drop(columns="seed")
    M[[c for c in M if c != "length"]] *= 100
    print(M[["rouge2_precision", "rouge2_recall", "rouge2_f1", "rouge1_recall", "rougeL_recall", "labse", "num_recall", "length", "cut", "cut_in_training_pool"]].round(2).to_string())
    print(f"human headlines cut by the limit: {100*cut_share(list(golds.values())):.2f}%")
    out = []
    for arm in ("mix", "ruler"):
        for a in (1, 0):
            print(f"\n{arm}: G5 - G{a}, per seed")
            for m in [*names, "labse", "num_recall"]:
                r = [bootstrap_ci((S[arm, s, 5][m] - S[arm, s, a][m]).to_numpy()) for s in SEEDS]
                out += [{"arm": arm, "from": a, "metric": m, "seed": s, "diff": u, "lo": v, "hi": w} for s, (u, v, w) in zip(SEEDS, r)]
                print(f"  {m:18s} " + "  ".join(f"{100*u:+.2f} [{100*v:.2f}, {100*w:.2f}]" for u, v, w in r) + f"   meets the rule: {three_conditions(r)}")
    pd.DataFrame(out).to_csv(p("results", "length_changes.csv"), index=False)


if __name__ == "__main__":
    check() if sys.argv[1:] == ["check"] else main()
