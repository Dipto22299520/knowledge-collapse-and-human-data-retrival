"""Fine-tune BanglaT5-small (full fine-tuning), resumable.

Saves in run_dir:
  last/        the final model. THE CHAIN USES THIS (plan section 3: always last checkpoint).
  best/        best validation ROUGE-2 (monitoring only; chain ignores it unless
               config chain.checkpoint is set to "best", which leaks human signal).
  ckpt/        resume state (deleted when the run finishes)
  val_history.json, train_log.json, DONE

Example:
  python src/train.py --run-dir runs/seed1/G0 --pool A --summaries human --seed 1
"""
from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from tqdm.auto import tqdm

from common import (assert_no_test_leak, guard_not_finished, is_done, load_clean, load_config,
                    load_split, mark_done, p, read_jsonl, timed)
from modeling import LiveScorer, article_ids, generate, load_model, max_target_len, tokenizer

cfg = load_config()


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def human_picks(n: int, human_frac: float, mix_seed: int) -> list[int]:
    """Positions (in the pool) whose summary stays human. The same for every run with the same seed."""
    if human_frac <= 0:
        return []
    return np.random.RandomState(mix_seed).choice(n, int(round(human_frac * n)), replace=False).tolist()


def load_targets(ids, summaries: str, human_frac=0.0, mix_seed=0) -> dict[int, str]:
    """summaries: 'human' or a path to a jsonl of {id, summary} written by a previous model.
    human_frac: replace this share of synthetic summaries with human ones (prevention runs)."""
    df = load_clean()
    human = dict(zip(ids, df.loc[ids, "summary"].tolist()))
    if summaries == "human":
        return human
    syn = {r["id"]: r["summary"] for r in read_jsonl(p(summaries))}
    missing = [i for i in ids if i not in syn]
    if missing:
        raise SystemExit(f"{len(missing)} training ids have no synthetic summary in {summaries}")
    out = {i: syn[i] for i in ids}  # NOT filtered: empty/broken kept (plan section 3)
    for j in human_picks(len(ids), human_frac, mix_seed):
        out[ids[j]] = human[ids[j]]
    return out


def collate(enc_src, enc_tgt, pad):
    L = max(len(x) for x in enc_src)
    T = max(1, max(len(y) for y in enc_tgt))
    x = torch.full((len(enc_src), L), pad, dtype=torch.long)
    a = torch.zeros_like(x)
    y = torch.full((len(enc_tgt), T), -100, dtype=torch.long)
    for j, (s, t) in enumerate(zip(enc_src, enc_tgt)):
        x[j, : len(s)] = torch.tensor(s); a[j, : len(s)] = 1
        if t:
            y[j, : len(t)] = torch.tensor(t)
    return x, a, y


def protected_loss(model, x, a, y, is_human):
    """Only human-written examples send gradient into the encoder; synthetic ones still train the decoder.
    The embedding table is shared by both sides, so it still gets gradient from every example."""
    h = model.get_encoder()(input_ids=x, attention_mask=a).last_hidden_state
    h = torch.where(is_human[:, None, None], h, h.detach())
    return model(encoder_outputs=(h,), attention_mask=a, labels=y).loss


def weighted_loss(logits, y, w):
    """Token cross-entropy where each example counts w times. With all w = 1 this is the usual loss."""
    nll = torch.nn.functional.cross_entropy(logits.float().transpose(1, 2), y, reduction="none", ignore_index=-100)
    return (nll.sum(1) * w).sum() / ((y != -100).sum(1) * w).sum()


def seq_logp(logits, y):
    """Log-probability of each whole target."""
    nll = torch.nn.functional.cross_entropy(logits.float().transpose(1, 2), y, reduction="none", ignore_index=-100)
    return -nll.sum(1)


def preference_term(gap, ref_gap, beta, keep):
    """DPO/SPIN: raise log p(human) - log p(model's own) above its value before this stage. keep: pairs that differ."""
    t = -torch.nn.functional.logsigmoid(beta * (gap - ref_gap)) * keep
    return t.sum() / keep.sum().clamp(min=1)


def pair_logits(model, x, a, y, yneg):
    """Logits for the human and for the model-written headline of the same articles; the article is read once."""
    h = model.get_encoder()(input_ids=x, attention_mask=a).last_hidden_state
    return tuple(model(encoder_outputs=(h,), attention_mask=a, labels=t).logits for t in (y, yneg))


@torch.no_grad()
def reference_gaps(model, src, tgt, neg, pad, bs=64):
    """log p(human) - log p(model's own) for every pair, before the contrast stage changes the model."""
    model.eval()
    out = []
    for s in range(0, len(src), bs):
        x, a, y = collate(src[s : s + bs], tgt[s : s + bs], pad)
        yn = collate(src[s : s + bs], neg[s : s + bs], pad)[2]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lh, lm = pair_logits(model, x.cuda(), a.cuda(), y.cuda(), yn.cuda())
        out.append(seq_logp(lh, y.cuda()) - seq_logp(lm, yn.cuda()))
    model.train()
    return torch.cat(out)


def validate(model, val_ids, golds, sem, step, desc):
    live = LiveScorer(golds, sem)
    generate(model, val_ids, desc=desc, live=live)
    m = live.means(); m["step"] = step
    return m


def train(run_dir, pool, summaries, seed, init=None, max_examples=None, steps=None, human_frac=0.0,
          val_size=None, eval_every=None, no_semantic=False, human_encoder=False, human_only=False,
          synthetic_only=False, human_weight=1.0, contrast_beta=None):
    """human_encoder: only human examples update the encoder. human_only: train on the human share alone.
    synthetic_only: leave the human share out. human_weight: how often a human example counts in the loss.
    contrast_beta: with human_only, also prefer the human summary to the one in `summaries` (boost_plan.md)."""
    run_dir = p(run_dir)
    if is_done(run_dir):
        print(f"{run_dir} already DONE, skipping"); return run_dir
    guard_not_finished(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    T = cfg["training"]
    if T["epochs"] is None and not steps:
        raise SystemExit("config training.epochs is not set. Run `python src/run.py tune` first.")
    torch.cuda.empty_cache()  # give back memory cached by generation; otherwise training can spill into slow shared memory
    set_seed(seed)

    ids = load_split(pool)
    if max_examples:
        ids = ids[:max_examples]
    assert_no_test_leak(ids)
    mix_seed = seed * 1000 + 7
    picks = human_picks(len(ids), human_frac, mix_seed)
    if (human_encoder or human_only or synthetic_only or human_weight != 1.0) and not picks:
        raise SystemExit("human_encoder / human_only / synthetic_only / human_weight need human_frac > 0")
    if contrast_beta is not None and (not human_only or summaries == "human"):
        raise SystemExit("contrast_beta needs human_only and a file of model summaries")
    if human_weight != 1.0 and human_encoder:
        raise SystemExit("human_weight and human_encoder are not combined")
    if human_only:
        ids = [ids[j] for j in picks]
        targets = load_targets(ids, "human")
        is_human = np.ones(len(ids), dtype=bool)
    else:
        targets = load_targets(ids, summaries, human_frac, mix_seed=mix_seed)
        is_human = np.zeros(len(ids), dtype=bool)
        is_human[picks if summaries != "human" else slice(None)] = True
        if synthetic_only:
            ids, is_human = [i for i, h in zip(ids, is_human) if not h], np.zeros(len(ids) - len(picks), dtype=bool)
    tok = tokenizer()
    mtl = max_target_len()
    src = article_ids(ids)
    tgt = tok([targets[i] for i in ids], max_length=mtl, truncation=True).input_ids
    n_empty = sum(1 for i in ids if not targets[i].strip())
    neg = None
    if contrast_beta is not None:
        own = load_targets(ids, summaries)
        neg = tok([own[i] for i in ids], max_length=mtl, truncation=True).input_ids
        differs = torch.tensor([float(u != v) for u, v in zip(tgt, neg)]).cuda()

    bs, ga = T["batch_size"], T["grad_accum"]
    steps_per_epoch = math.ceil(len(ids) / (bs * ga))
    total = steps or steps_per_epoch * T["epochs"]
    # full sample order for every step, fixed by the seed -> exact resume
    g = torch.Generator().manual_seed(seed)
    n_epochs_needed = math.ceil(total * bs * ga / len(ids)) + 1
    order = torch.cat([torch.randperm(len(ids), generator=g) for _ in range(n_epochs_needed)]).tolist()

    model = load_model(init)
    model.config.use_cache = False
    opt = torch.optim.AdamW(model.parameters(), lr=T["lr"], weight_decay=T["weight_decay"], fused=True)
    warm = int(T["warmup_frac"] * total)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / max(1, warm) if s < warm else max(0.0, (total - s) / max(1, total - warm)))

    # validation (monitoring + best/ checkpoint)
    vcfg = cfg.get("validation", {})
    val_size = val_size if val_size is not None else vcfg.get("size", 500)
    eval_every = eval_every or vcfg.get("every_steps") or steps_per_epoch
    sem = None
    if val_size:
        from metrics import Semantic
        val_ids = load_split("val")[:val_size]
        vgold = dict(zip(val_ids, load_clean().loc[val_ids, "summary"].tolist()))
        if not no_semantic and vcfg.get("semantic", True):
            sem = Semantic()

    step, best, history = 0, -1.0, []
    ck = run_dir / "ckpt"
    if (ck / "state.pt").exists():
        st = torch.load(ck / "state.pt", weights_only=False)
        model.load_state_dict(torch.load(ck / "model.pt", weights_only=True))
        opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
        step, best, history = st["step"], st["best"], st["history"]
        torch.set_rng_state(st["rng_cpu"]); torch.cuda.set_rng_state(st["rng_cuda"])
        print(f"resumed {run_dir} at step {step}/{total}")

    def save_ckpt():
        ck.mkdir(exist_ok=True)
        torch.save(model.state_dict(), ck / "model.tmp"); (ck / "model.tmp").replace(ck / "model.pt")
        torch.save({"opt": opt.state_dict(), "sched": sched.state_dict(), "step": step, "best": best,
                    "history": history, "rng_cpu": torch.get_rng_state(),
                    "rng_cuda": torch.cuda.get_rng_state()}, ck / "state.tmp")
        (ck / "state.tmp").replace(ck / "state.pt")

    pad = tok.pad_token_id
    if neg is not None:
        if step:
            raise RuntimeError("the contrast stage cannot resume in the middle: its reference is the starting model")
        ref_gap = reference_gaps(model, src, tgt, neg, pad)
    t0 = time.time()
    model.train()
    bar = tqdm(total=total, initial=step, desc=f"train {run_dir.relative_to(p())}", dynamic_ncols=True)
    run_loss = None
    while step < total:
        opt.zero_grad(set_to_none=True)
        loss_acc = 0.0
        for micro in range(ga):
            k0 = (step * ga + micro) * bs
            idx = order[k0 : k0 + bs]
            x, a, y = collate([src[i] for i in idx], [tgt[i] for i in idx], pad)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                if human_encoder:
                    loss = protected_loss(model, x.cuda(), a.cuda(), y.cuda(),
                                          torch.from_numpy(is_human[idx]).cuda()) / ga
                elif neg is not None:
                    yn = collate([src[i] for i in idx], [neg[i] for i in idx], pad)[2].cuda()
                    yh = y.cuda()
                    lh, lm = pair_logits(model, x.cuda(), a.cuda(), yh, yn)
                    pref = preference_term(seq_logp(lh, yh) - seq_logp(lm, yn), ref_gap[idx], contrast_beta, differs[idx])
                    loss = (weighted_loss(lh, yh, torch.ones(len(idx)).cuda()) + pref) / ga
                elif human_weight != 1.0:
                    w = torch.where(torch.from_numpy(is_human[idx]), human_weight, 1.0).cuda()
                    yy = y.cuda()
                    loss = weighted_loss(model(input_ids=x.cuda(), attention_mask=a.cuda(), labels=yy).logits, yy, w) / ga
                else:
                    loss = model(input_ids=x.cuda(), attention_mask=a.cuda(), labels=y.cuda()).loss / ga
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss at step {step}")
            loss.backward()
            loss_acc += loss.item()
        torch.nn.utils.clip_grad_norm_(model.parameters(), T["max_grad_norm"])
        opt.step(); sched.step(); step += 1
        run_loss = loss_acc if run_loss is None else 0.98 * run_loss + 0.02 * loss_acc
        bar.update(1)
        bar.set_postfix(loss=f"{run_loss:.4f}", lr=f"{sched.get_last_lr()[0]:.2e}", refresh=False)

        if val_size and (step % eval_every == 0 or step == total):
            m = validate(model, val_ids, vgold, sem, step, desc=f"  val @{step}")
            history.append(m)
            line = "  ".join(f"{k}={100*v:.2f}" for k, v in m.items() if k != "step")
            tag = ""
            if m["rouge2"] > best:
                best = m["rouge2"]; tag = "  <- best, saved best/"
                if (run_dir / "best").exists():
                    shutil.rmtree(run_dir / "best")
                model.save_pretrained(run_dir / "best")
            tqdm.write(f"[val step {step}] {line}{tag}")
            model.train()
        if step % T["checkpoint_every"] == 0 and step < total:
            save_ckpt()
    bar.close()

    model.save_pretrained(run_dir / "last")
    tok.save_pretrained(run_dir / "last")
    info = {"pool": pool, "summaries": summaries, "seed": seed, "init": init or cfg["model_name"],
            "n_examples": len(ids), "empty_targets": n_empty, "human_frac": human_frac, "steps": total,
            "human_encoder": human_encoder, "human_only": human_only, "synthetic_only": synthetic_only,
            "human_weight": human_weight, "contrast_beta": contrast_beta,
            "final_train_loss_ema": run_loss, "best_val_rouge2": best, "seconds_this_session": time.time() - t0}
    (run_dir / "val_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    (run_dir / "train_log.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    shutil.copy(p("config.yaml"), run_dir / "config.yaml")
    mark_done(run_dir, info)
    shutil.rmtree(ck, ignore_errors=True)
    return run_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--pool", required=True, choices=["A", "B", "C"])
    ap.add_argument("--summaries", default="human", help="'human' or path to jsonl of model summaries")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--init", default=None, help="start from this model dir (default: original BanglaT5-small)")
    ap.add_argument("--max-examples", type=int, default=None)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--human-frac", type=float, default=0.0)
    ap.add_argument("--val-size", type=int, default=None)
    ap.add_argument("--eval-every", type=int, default=None)
    ap.add_argument("--no-semantic", action="store_true")
    a = ap.parse_args()
    with timed(f"train {a.run_dir}", pool=a.pool, n=a.max_examples):
        train(a.run_dir, a.pool, a.summaries, a.seed, a.init, a.max_examples, a.steps, a.human_frac,
              a.val_size, a.eval_every, a.no_semantic)


if __name__ == "__main__":
    main()
