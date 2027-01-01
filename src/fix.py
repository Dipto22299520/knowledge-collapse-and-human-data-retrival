"""Can the same 10% human data stop the copying if it is used differently? (rules: fix_plan.md, xlsum/fix_plan.md)

Every arm sees the same human summaries. Only their use changes.
  mix      beam-search summaries + 10% human summaries (the usual way)
  sample   one sampled summary per article + 10% human
  pick     16 sampled summaries per article; drop those with a number that is not in the article, keep the
           one that agrees most with the others + 10% human
  ruler    as pick, but only among candidates whose copying matches the human summaries + 10% human
  encoder  as mix, but only human examples update the encoder
  both     ruler + encoder
  human    control: the 10% human pairs alone, same number of steps, no loop

  python src/fix.py --seeds 1 2 3 --arms mix ruler human        headlines
  COLLAPSE_DATASET=xlsum python src/fix.py --seeds 1 2 3        XL-Sum, all arms
"""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter

import numpy as np
import torch
from tqdm.auto import tqdm

from common import DATASET, load_clean, load_config, load_split, ngrams, normalize_text, numbers, p, read_jsonl, timed, words, write_jsonl
from evaluate import gen_to_file
from modeling import article_ids, load_model, max_target_len, tokenizer
from run import model_path, pool_for_round, test_and_score
from train import human_picks, train

cfg = load_config()
FRAC, TOP_P, SLACK = 0.1, 0.95, 0.1
TEMPS, K = (0.5, 0.8), 8  # K candidates at each temperature
ARMS = {  # where the training summaries come from, encoder protection
    "mix": ("beam", False), "sample": ("sample", False), "pick": ("pick", False), "ruler": ("ruler", False),
    "encoder": ("beam", True), "both": ("ruler", True),
}


def copy_share(summary: str, article3: set) -> float:
    """Same as copy3 in metrics.py, with the article 3-grams computed once."""
    g = ngrams(words(summary), 3)
    return sum(x in article3 for x in g) / len(g) if g else float("nan")


def agreement(cands: list[str]) -> list[float]:
    """Mean word overlap (F1) of each candidate with the other candidates of the same article."""
    c = [Counter(words(t)) for t in cands]
    n = [sum(x.values()) for x in c]
    m = np.zeros((len(c), len(c)))
    for i in range(len(c)):
        for j in range(i):
            if n[i] and n[j]:
                m[i, j] = m[j, i] = 2 * sum((c[i] & c[j]).values()) / (n[i] + n[j])
    return (m.sum(1) / max(1, len(c) - 1)).tolist()


def top_opening(summaries: list[str]) -> tuple[str, float]:
    """The most common first word and the share of summaries that open with it."""
    first = Counter(w[0] for w in map(words, summaries) if w)
    w, n = first.most_common(1)[0]
    return w, n / len(summaries)


def report_opening(name, out):
    w, share = top_opening([r["summary"] for r in read_jsonl(p(out))])
    print(f"[opening] {name}: {100*share:.1f}% start with '{w}'", flush=True)
    return share


def choose(copies: np.ndarray, score: np.ndarray, allowed: np.ndarray, human: np.ndarray | None, slack=SLACK) -> np.ndarray:
    """Pick one candidate per article: the best `score` among the allowed ones.

    copies, score, allowed: (articles, candidates). If no candidate of an article is allowed, all of them are.
    human: copy shares of the human summaries, or None for no ruler. With the ruler, articles are ranked by the
    mean copying of their candidates, the r-th article gets the r-th human quantile as its target, and only
    candidates within `slack` of the closest one stay in the race."""
    allowed = allowed | ~allowed.any(1, keepdims=True)
    if human is not None:
        c = np.where(np.isnan(copies), 1.0, copies)  # under 3 words: counts as fully copied
        n = len(c)
        rank = np.empty(n, dtype=int)
        rank[np.argsort(c.mean(1), kind="stable")] = np.arange(n)
        target = np.quantile(human[~np.isnan(human)], (rank + 0.5) / n)
        d = np.where(allowed, np.abs(c - target[:, None]), np.inf)
        allowed = allowed & (d <= d.min(1, keepdims=True) + slack)
    return np.where(allowed, score, -np.inf).argmax(1)


@torch.no_grad()
def candidates(model_dir, pool, out, seed, rnd, temps=TEMPS, k=K, bs=32):
    """k sampled summaries per article at each temperature. Resumable."""
    out = p(out)
    flag = out.with_suffix(".done")
    if flag.exists():
        return out
    ids = load_split(pool)
    have = {r["id"] for r in read_jsonl(out)} if out.exists() else set()
    torch.cuda.empty_cache()  # training leaves cached memory; generation would spill into slow shared memory
    tok, model = tokenizer(), load_model(model_dir).eval()
    enc = dict(zip(ids, article_ids(ids)))
    order = sorted(ids, key=lambda i: (-len(enc[i]), i))
    with timed(f"candidates {out.relative_to(p()).as_posix()}", n=len(ids), k=k * len(temps)):
        for s in tqdm(range(0, len(order), bs), desc=f"candidates {out.stem}", dynamic_ncols=True):
            b = order[s : s + bs]
            if all(i in have for i in b):
                continue
            L = max(len(enc[i]) for i in b)
            x = torch.full((len(b), L), tok.pad_token_id)
            a = torch.zeros_like(x)
            for j, i in enumerate(b):
                x[j, : len(enc[i])] = torch.tensor(enc[i])
                a[j, : len(enc[i])] = 1
            torch.manual_seed(seed * 1_000_003 + rnd * 10_007 + s)  # same draw after a crash
            c = [[] for _ in b]
            for temp in temps:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    o = model.generate(input_ids=x.cuda(), attention_mask=a.cuda(), do_sample=True, temperature=temp,
                                       top_p=TOP_P, top_k=0, num_beams=1, num_return_sequences=k,
                                       max_new_tokens=max_target_len())
                t = [normalize_text(z) for z in tok.batch_decode(o, skip_special_tokens=True)]
                for j in range(len(b)):
                    c[j] += t[j * k : j * k + k]
            write_jsonl(out, [{"id": i, "cands": c[j]} for j, i in enumerate(b) if i not in have], mode="a")
    del model
    torch.cuda.empty_cache()
    flag.write_text("ok")
    return out


def select(cand_file, out, pool, seed, ruler: bool):
    """Write the chosen summary per article. The ruler is the copying of this round's human share only."""
    out = p(out)
    if out.exists():
        return
    df, ids = load_clean(), load_split(pool)
    rows = {r["id"]: r for r in read_jsonl(p(cand_file))}
    a3 = {i: set(ngrams(words(df.loc[i, "text"]), 3)) for i in ids}
    copies = np.array([[copy_share(t, a3[i]) for t in rows[i]["cands"]] for i in ids])
    human = np.array([copy_share(df.loc[ids[j], "summary"], a3[ids[j]])
                      for j in human_picks(len(ids), FRAC, seed * 1000 + 7)])
    an = {i: set(numbers(df.loc[i, "text"])) for i in ids}
    allowed = np.array([[bool(words(t)) and all(z in an[i] for z in numbers(t)) for t in rows[i]["cands"]] for i in ids])
    score = np.array([agreement(rows[i]["cands"]) for i in ids])
    best = choose(copies, score, allowed, human if ruler else None)
    chosen = copies[np.arange(len(ids)), best]
    stats = {"human": np.nanmean(human), "all_candidates": np.nanmean(copies), "chosen": np.nanmean(chosen),
             "candidates_allowed": allowed.mean(), "articles_none_allowed": (~allowed.any(1)).mean()}
    print("ruler: " + "  ".join(f"{k} {100*v:.1f}%" for k, v in stats.items()), flush=True)
    out.with_suffix(".stats.json").write_text(json.dumps({k: float(v) for k, v in stats.items()}, indent=2))
    tmp = out.with_suffix(".tmp")
    write_jsonl(tmp, [{"id": i, "summary": rows[i]["cands"][b]} for i, b in zip(ids, best)])
    tmp.replace(out)


def training_summaries(kind, model_dir, pool, prefix, seed, rnd):
    if kind == "beam":
        out = f"{prefix}.jsonl"
        gen_to_file(model_dir, pool, out, desc=f"gen {prefix}")
        return out
    if kind == "sample":
        cand, out = f"{prefix}_cand1.jsonl", f"{prefix}_sample.jsonl"
        candidates(model_dir, pool, cand, seed, rnd, temps=TEMPS[:1], k=1)
        if not p(out).exists():
            write_jsonl(p(out), [{"id": r["id"], "summary": r["cands"][0]} for r in read_jsonl(p(cand))])
        return out
    cand, out = f"{prefix}_cand{K * len(TEMPS)}.jsonl", f"{prefix}_{kind}.jsonl"
    candidates(model_dir, pool, cand, seed, rnd)
    select(cand, out, pool, seed, ruler=kind == "ruler")
    return out


def round_steps():
    T = cfg["training"]
    return math.ceil(len(load_split("A")) / T["batch_size"]) * T["epochs"]


def base(seed):
    """G0 trained on this machine. Its own name, so the first study's G0 results are never overwritten."""
    rd, name = f"runs/fix_base/seed{seed}", f"fix_base_s{seed}"
    with timed(f"train {rd}"):
        train(rd, "A", "human", seed=seed, eval_every=10**9)
    out = f"outputs/fix_base/{name}_test.jsonl"
    test_and_score(name, rd, out, seed, 0)
    if report_opening(name, out) > 0.10 and not DATASET:  # headline plan; the XL-Sum runs were made without it
        raise SystemExit(f"{name} fails the health check in fix_plan.md: the loop would start from a faulty model.")


def arm_chain(arm, seed):
    kind, protect = ARMS[arm]
    prev = f"runs/fix_base/seed{seed}"
    for k in range(1, cfg["chain"]["rounds"] + 1):
        pool = pool_for_round(k)
        prefix = f"outputs/fix_base/seed{seed}_G0_on_{pool}" if k == 1 else f"outputs/fix_{arm}/seed{seed}/G{k-1}_on_{pool}"
        syn = training_summaries(kind, model_path(prev), pool, prefix, seed, k)
        rd = f"runs/fix_{arm}/seed{seed}/G{k}"
        with timed(f"train {rd}"):
            # one validation at the end instead of every epoch: monitoring only, it does not change the model
            train(rd, pool, syn, seed=seed, human_frac=FRAC, human_encoder=protect, eval_every=10**9)
        out = f"outputs/fix_{arm}/seed{seed}/G{k}_test.jsonl"
        test_and_score(f"fix_{arm}_s{seed}_G{k}", rd, out, seed, k)
        report_opening(f"fix_{arm}_s{seed}_G{k}", out)
        prev = rd


def human_alone(seed):
    """The human pairs an arm sees in its last round, and nothing else. Same steps as one round."""
    rd, name = f"runs/fix_human/seed{seed}", f"fix_human_s{seed}"
    with timed(f"train {rd}"):
        train(rd, pool_for_round(cfg["chain"]["rounds"]), "human", seed=seed, human_frac=FRAC, human_only=True,
              steps=round_steps(), eval_every=10**9)
    test_and_score(name, rd, f"outputs/fix_human/{name}_test.jsonl", seed, -2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--arms", nargs="*", default=["mix", "both", "human", "ruler", "encoder", "pick", "sample"],
                    choices=[*ARMS, "human"])
    a = ap.parse_args()
    for s in a.seeds:
        base(s)
        for arm in a.arms:
            human_alone(s) if arm == "human" else arm_chain(arm, s)


if __name__ == "__main__":
    main()
