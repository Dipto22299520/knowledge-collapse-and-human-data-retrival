"""Can a judge learned from 2,000 human headlines pick better training headlines? Rules: judge_plan.md

  python src/judge.py --seeds 1 2 3     train the judges, score their picks (results/judge/seed*.csv; skips finished seeds)
  python src/judge.py report            apply the pass/fail rule
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm

from common import DATASET, load_clean, load_split, ngrams, numbers, p, read_jsonl, timed, words
from fix import FRAC, agreement, copy_share
from metrics import Semantic, _rouge, bootstrap_ci
from modeling import article_ids, load_model, max_target_len, tokenizer
from run import model_path
from train import human_picks

POOL, N_DEV, TAU, LR, EPOCHS, BS = "B", 400, 0.1, 1e-4, 5, 8
BEAM = 16  # position of the beam headline among the 17


# ---------------------------------------------------------------- text side (CPU, in parallel)

def closeness(pred, gold):
    """ROUGE-1, ROUGE-2, ROUGE-L F1."""
    if not pred.strip():
        return 0.0, 0.0, 0.0
    r = _rouge().score(gold, pred)
    return r["rouge1"].fmeasure, r["rouge2"].fmeasure, r["rougeL"].fmeasure


def describe(job):
    """Per candidate: agreement, copy share, length, share of supported numbers, beam flag; and closeness if a gold is given."""
    cands, article, gold = job
    a3, an = set(ngrams(words(article), 3)), set(numbers(article))
    ag = agreement(cands)
    f = []
    for k, t in enumerate(cands):
        n = numbers(t)
        c = copy_share(t, a3)
        f.append((ag[k], 1.0 if np.isnan(c) else c, len(words(t)), np.mean([z in an for z in n]) if n else 1.0, k == BEAM))
    return np.array(f, dtype=np.float32), np.array([closeness(t, gold) for t in cands], dtype=np.float32) if gold is not None else None


# ---------------------------------------------------------------- neural judge

class Judge(torch.nn.Module):
    """The previous summarizer plus one score output. Starts as the summarizer's own preference."""

    def __init__(self, path):
        super().__init__()
        self.t5 = load_model(path)
        self.head = torch.nn.Linear(self.t5.config.d_model, 1).cuda()
        torch.nn.init.zeros_(self.head.weight); torch.nn.init.zeros_(self.head.bias)
        self.prior = torch.nn.Parameter(torch.ones(1).cuda())

    def forward(self, x, a, y):
        """x, a: (articles, tokens). y: (articles, candidates, tokens), -100 = padding. -> score and mean log p, (articles, candidates)"""
        n, k, t = y.shape
        h = self.t5.get_encoder()(input_ids=x, attention_mask=a).last_hidden_state
        h, a = h.repeat_interleave(k, 0), a.repeat_interleave(k, 0)
        y = y.reshape(n * k, t)
        pad = self.t5.config.pad_token_id
        full = torch.cat([y.new_full((n * k, 1), self.t5.config.decoder_start_token_id), y.masked_fill(y == -100, pad)], 1)
        o = self.t5(encoder_outputs=(h,), attention_mask=a, decoder_input_ids=full, output_hidden_states=True)
        nll = torch.nn.functional.cross_entropy(o.logits[:, :-1].float().transpose(1, 2), y, reduction="none", ignore_index=-100)
        size = (y != -100).sum(1)
        logp = -nll.sum(1) / size
        last = o.decoder_hidden_states[-1][torch.arange(n * k, device=y.device), size]  # after reading the end mark
        return (self.prior * logp + self.head(last.float()).squeeze(1)).view(n, k), logp.view(n, k)


def rank_loss(score, target):
    """Listwise: the score distribution over the candidates should match softmax(target / TAU)."""
    return -(torch.softmax(target / TAU, 1) * torch.log_softmax(score, 1)).sum(1).mean()


def batch(arts, cands, idx, pad):
    L, T = max(len(arts[i]) for i in idx), max(len(t) for i in idx for t in cands[i])
    x = torch.full((len(idx), L), pad)
    y = torch.full((len(idx), len(cands[0]), T), -100)
    for j, i in enumerate(idx):
        x[j, : len(arts[i])] = torch.tensor(arts[i])
        for k, t in enumerate(cands[i]):
            y[j, k, : len(t)] = torch.tensor(t)
    return x.cuda(), (torch.arange(L)[None] < torch.tensor([len(arts[i]) for i in idx])[:, None]).long().cuda(), y.cuda()


@torch.no_grad()
def scores(judge, arts, cands, idx, pad, desc):
    judge.eval()
    S, P = {}, {}
    order = sorted(idx, key=lambda i: -len(arts[i]))
    for s in tqdm(range(0, len(order), 16), desc=desc, dynamic_ncols=True):
        b = order[s : s + 16]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            sc, lp = judge(*batch(arts, cands, b, pad))
        for i, u, v in zip(b, sc.float().cpu().numpy(), lp.float().cpu().numpy()):
            S[i], P[i] = u, v
    judge.train()
    return np.stack([S[i] for i in idx]), np.stack([P[i] for i in idx])


def fit_neural(judge, arts, cands, target, fit, dev, r2, seed, pad):
    """Keeps the epoch whose picks have the best ROUGE-2 on the 400 dev articles."""
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    rs = np.random.RandomState(seed)
    opt = torch.optim.AdamW(judge.parameters(), lr=LR, weight_decay=0.0, fused=True)
    total = EPOCHS * (len(fit) // BS)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / (0.05 * total), max(0.0, (total - s) / (0.95 * total))))
    best, keep = -1.0, None
    for e in range(EPOCHS):
        o = rs.permutation(fit)
        losses = []
        for s in tqdm(range(0, len(o) - BS + 1, BS), desc=f"judge s{seed} epoch {e+1}", dynamic_ncols=True):
            b = o[s : s + BS]
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                sc, _ = judge(*batch(arts, cands, b, pad))
            loss = rank_loss(sc.float(), torch.from_numpy(target[b]).cuda())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(judge.parameters(), 1.0)
            opt.step(); sched.step(); losses.append(loss.item())
        got = picked(r2[dev], scores(judge, arts, cands, dev, pad, "dev")[0]).mean()
        print(f"  epoch {e+1}: loss {np.mean(losses):.4f}  dev ROUGE-2 of the picks {100*got:.2f}", flush=True)
        if got > best:
            best, keep = got, {k: v.detach().cpu().clone() for k, v in judge.state_dict().items()}
    judge.load_state_dict(keep)


# ---------------------------------------------------------------- choosing

def picked(values, score):
    """The value of the best-scored candidate of each article."""
    return values[np.arange(len(values)), score.argmax(1)]


def within(s):
    return (s - s.mean(1, keepdims=True)) / (s.std(1, keepdims=True) + 1e-6)


def table(feats, logp):
    """Raw values and values relative to the other candidates of the article."""
    f = np.concatenate([feats, logp[..., None], (logp * feats[..., 2])[..., None]], 2)
    return np.concatenate([f, f - f.mean(1, keepdims=True)], 2)


def run_seed(seed):
    out = p("results", "judge", f"seed{seed}.csv")
    if out.exists():
        print(f"{out.name} exists, skipping"); return
    df, ids = load_clean(), load_split(POOL)
    base = f"outputs/fix_base/seed{seed}_G0_on_{POOL}"
    C = {r["id"]: r["cands"] for r in read_jsonl(p(f"{base}_cand16.jsonl"))}
    beam = {r["id"]: r["summary"] for r in read_jsonl(p(f"{base}.jsonl"))}
    texts = [C[i] + [beam[i]] for i in ids]
    golds, arts_t = df.loc[ids, "summary"].tolist(), df.loc[ids, "text"].tolist()
    human = np.array(human_picks(len(ids), FRAC, seed * 1000 + 7))
    fit, dev = human[N_DEV:], human[:N_DEV]
    rest = np.setdiff1d(np.arange(len(ids)), human)
    with timed(f"judge describe s{seed}"), ProcessPoolExecutor(8) as ex:
        D = list(ex.map(describe, zip(texts, arts_t, golds), chunksize=200))
    feats, close = np.stack([d[0] for d in D]), np.stack([d[1] for d in D])
    # closeness of the 18,000 is computed here for scoring; the judges only ever see close[fit] and close[dev]
    target, r2 = close.mean(2), close[..., 1]

    tok, arts = tokenizer(), article_ids(ids)
    uniq = sorted({t for ts in texts for t in ts})
    enc = dict(zip(uniq, tok(uniq, max_length=max_target_len(), truncation=True).input_ids))
    cands = [[enc[t] for t in ts] for ts in texts]
    torch.cuda.empty_cache()
    with timed(f"judge train s{seed}"):
        judge = Judge(model_path(f"runs/fix_base/seed{seed}"))
        lp = np.zeros(feats.shape[:2], dtype=np.float32)
        lp[human] = scores(judge, arts, cands, human, tok.pad_token_id, "own preference")[1]  # before any judge training
        lp[rest] = scores(judge, arts, cands, rest, tok.pad_token_id, "own preference")[1]
        fit_neural(judge, arts, cands, target, fit, dev, r2, seed, tok.pad_token_id)
        from sklearn.ensemble import HistGradientBoostingRegressor
        X = table(feats, lp)
        rel = target - target.mean(1, keepdims=True)
        trees = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=100, random_state=seed)
        trees.fit(X[fit].reshape(-1, X.shape[2]), rel[fit].ravel())
        by_trees = lambda idx: trees.predict(X[idx].reshape(-1, X.shape[2])).reshape(len(idx), -1)
        both = lambda n, t: within(n) + within(t)
        nd, td = scores(judge, arts, cands, dev, tok.pad_token_id, "dev")[0], by_trees(dev)
        on_dev = {k: float(picked(r2[dev], s).mean()) for k, s in {"neural": nd, "features": td, "both": both(nd, td)}.items()}
        version = max(on_dev, key=on_dev.get)
        print(f"seed {seed} dev ROUGE-2: " + "  ".join(f"{k} {100*v:.2f}" for k, v in on_dev.items())
              + f"  beam {100*r2[dev][:, BEAM].mean():.2f}  -> {version}", flush=True)
        nr, tr = scores(judge, arts, cands, rest, tok.pad_token_id, "the other 18,000")[0], by_trees(rest)
    S = {"neural": nr, "features": tr, "both": both(nr, tr)}
    choice = {"judge": S[version].argmax(1), **{f"judge_{k}": s.argmax(1) for k, s in S.items()},
              "beam": np.full(len(rest), BEAM), "agreed": feats[rest][:, :BEAM, 0].argmax(1), "best": r2[rest].argmax(1)}
    del judge
    torch.cuda.empty_cache()
    sem, rows = Semantic(bertscore=False), []
    for name, c in choice.items():
        t = [texts[i][k] for i, k in zip(rest, c)]
        g = [golds[i] for i in rest]
        labse = np.concatenate([np.asarray(sem.labse(t[s : s + 512], g[s : s + 512])) for s in range(0, len(t), 512)])
        rows.append(pd.DataFrame({
            "seed": seed, "pick": name, "article_id": [ids[i] for i in rest], "rouge1": close[rest, c, 0], "rouge2": close[rest, c, 1],
            "rougeL": close[rest, c, 2], "labse": labse, "copy3": feats[rest, c, 1], "length": feats[rest, c, 2],
            "bad_numbers": [np.mean([z not in set(numbers(arts_t[i])) for z in numbers(x)]) if numbers(x) else np.nan for i, x in zip(rest, t)],
            "headline": t}))
    out.parent.mkdir(parents=True, exist_ok=True)
    p("results", "judge", f"seed{seed}.json").write_text(json.dumps({"version": version, "dev_rouge2": on_dev}, indent=2))
    tmp = out.with_suffix(".tmp")
    pd.concat(rows).to_csv(tmp, index=False, encoding="utf-8")
    tmp.replace(out)


# ---------------------------------------------------------------- rule

def verdict(vs_beam, vs_agreed, labse, bad_numbers):
    """judge_plan.md. vs_*: (mean, lo, hi) per seed in points. labse, bad_numbers: mean difference judge - beam in points."""
    c = {"beats the normal headline": all(lo > 0 for _, lo, _ in vs_beam) and np.mean([m for m, _, _ in vs_beam]) >= 1.0,
         "beats the free choice": all(lo > 0 for _, lo, _ in vs_agreed),
         "meaning not worse": labse >= 0, "no extra invention": bad_numbers <= 1.0}
    return {k: bool(v) for k, v in c.items()}


def report(seeds):
    D = pd.concat([pd.read_csv(p("results", "judge", f"seed{s}.csv")) for s in seeds])
    cols = ["rouge1", "rouge2", "rougeL", "labse", "copy3", "bad_numbers", "length"]
    M = D.groupby(["pick", "seed"])[cols].mean()
    M[[c for c in cols if c != "length"]] *= 100
    print(M.groupby("pick").mean().round(2).to_string(), "\n\n", M["rouge2"].unstack().round(2).to_string(), "\n", sep="")
    ci = {}
    for other in ("beam", "agreed"):
        ci[other] = []
        for s in seeds:
            w = D[D.seed == s].pivot(index="article_id", columns="pick", values="rouge2")
            ci[other].append(tuple(100 * v for v in bootstrap_ci((w["judge"] - w[other]).to_numpy())))
        print(f"judge - {other}: " + "  ".join(f"{m:+.2f} [{lo:.2f}, {hi:.2f}]" for m, lo, hi in ci[other]))
    A = M.groupby("pick").mean()
    v = verdict(ci["beam"], ci["agreed"], A.at["judge", "labse"] - A.at["beam", "labse"], A.at["judge", "bad_numbers"] - A.at["beam", "bad_numbers"])
    room = (A.at["judge", "rouge2"] - A.at["beam", "rouge2"]) / (A.at["best", "rouge2"] - A.at["beam", "rouge2"])
    print("\n" + "\n".join(f"{k}: {x}" for k, x in v.items()) + f"\nshare of the room reached: {100*room:.1f}%\nPASS: {all(v.values())}")
    A.to_csv(p("results", "judge", "summary.csv"))
    p("results", "judge", "verdict.json").write_text(json.dumps({**v, "pass": all(v.values()), "vs_beam": ci["beam"], "vs_agreed": ci["agreed"], "room": room}, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", nargs="?", default="run", choices=["run", "report"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    a = ap.parse_args()
    if DATASET:
        raise SystemExit("headlines only")
    if a.what == "report":
        return report(a.seeds)
    for s in a.seeds:
        run_seed(s)


if __name__ == "__main__":
    main()
