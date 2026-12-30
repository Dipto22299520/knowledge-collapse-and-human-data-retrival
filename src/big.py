"""A bigger, decoder-only model in the same loop: sarvam-1 (2.5B) with LoRA on XL-Sum Bengali. Rules: xlsum/big_plan.md

  COLLAPSE_DATASET=xlsum python src/big.py base             G0, then the health check
  COLLAPSE_DATASET=xlsum python src/big.py mix ruler        the loop; arms take turns, so rounds stay matched
Every step resumes after a crash and skips finished work.
"""
from __future__ import annotations

import argparse
import json
import math
from functools import lru_cache

import torch
import torch.nn as nn
from tqdm.auto import tqdm

from common import DATASET, is_done, load_clean, load_split, mark_done, normalize_text, p, read_jsonl, timed, words, write_jsonl
from fix import FRAC, K, TEMPS, TOP_P, select
from run import pool_for_round
from train import load_targets, set_seed

MODEL = "D:/models/sarvamai__sarvam-1"
SRC, TGT = 768, 80  # 768 of its tokens cover about the same text as BanglaT5's 512
RANK, ALPHA, LR, EPOCHS, BS, WARM = 16, 32, 2e-4, 3, 16, 0.05
ROUNDS, CKPT_EVERY = 3, 100
MAX_BD = 0.35  # health check: 1.5 x the human share of summaries that open with a form of "বাংলাদেশ"


class LoRA(nn.Module):
    def __init__(self, base, r=RANK, alpha=ALPHA):
        super().__init__()
        self.base, self.k = base, alpha / r
        self.A = nn.Parameter(torch.empty(r, base.in_features, device=base.weight.device))
        self.B = nn.Parameter(torch.zeros(base.out_features, r, device=base.weight.device))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, x):
        return self.base(x) + ((x.to(self.A.dtype) @ self.A.T) @ self.B.T).to(x.dtype) * self.k


class LastOnly(nn.Module):
    """Generation needs logits for the last position only; all positions do not fit in memory."""
    def __init__(self, head):
        super().__init__()
        self.head = head

    def forward(self, x):
        return self.head(x[:, -1:])


def add_lora(m):
    m.requires_grad_(False)
    for layer in m.model.layers:
        for parent, names in ((layer.self_attn, ("q_proj", "k_proj", "v_proj", "o_proj")),
                              (layer.mlp, ("gate_proj", "up_proj", "down_proj"))):
            for n in names:
                setattr(parent, n, LoRA(getattr(parent, n)))
    m.lm_head = LastOnly(m.lm_head)
    return m


def lora_state(m):
    return {n: q.detach().cpu().clone() for n, q in m.named_parameters() if q.requires_grad}


@lru_cache(maxsize=1)
def tok():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(MODEL)


def pad_id():
    return tok().pad_token_id if tok().pad_token_id is not None else tok().unk_token_id


def load(run_dir=None):
    from transformers import AutoModelForCausalLM
    m = add_lora(AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16, attn_implementation="sdpa",
                                                      low_cpu_mem_usage=True).cuda())
    if run_dir:
        bad = m.load_state_dict(torch.load(p(run_dir, "lora.pt"), weights_only=True), strict=False).unexpected_keys
        assert not bad, bad
    return m


@lru_cache(maxsize=4)
def prompts(pool):
    df, t = load_clean(), tok()
    sep = t("\nসারাংশ: ", add_special_tokens=False).input_ids
    ids = load_split(pool)
    return {i: [t.bos_token_id] + e[:SRC] + sep
            for i, e in zip(ids, t(df.loc[ids, "text"].tolist(), add_special_tokens=False).input_ids)}


def train(rd, pool, summaries, seed, human_frac=0.0):
    run = p(rd)
    if is_done(run):
        return
    run.mkdir(parents=True, exist_ok=True)
    set_seed(seed)
    ids, t = load_split(pool), tok()
    targets = load_targets(ids, summaries, human_frac, mix_seed=seed * 1000 + 7)
    src = prompts(pool)
    tgt = {i: t(targets[i], add_special_tokens=False).input_ids[:TGT] + [t.eos_token_id] for i in ids}
    per_epoch = math.ceil(len(ids) / BS)
    total, g = per_epoch * EPOCHS, torch.Generator().manual_seed(seed)
    batches = [e[k:k + BS].tolist() for e in (torch.randperm(len(ids), generator=g) for _ in range(EPOCHS))
               for k in range(0, len(ids), BS)]
    m = load()
    m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    ps = [q for q in m.parameters() if q.requires_grad]
    opt = torch.optim.AdamW(ps, lr=LR, weight_decay=0.0, fused=True)
    warm = max(1, int(WARM * total))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / warm, max(0.0, (total - s) / (total - warm))))
    step, ck = 0, run / "ckpt.pt"
    if ck.exists():
        st = torch.load(ck, weights_only=False)
        m.load_state_dict(st["lora"], strict=False); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
        step = st["step"]
    m.train()
    avg, bar = None, tqdm(total=total, initial=step, desc=f"train {rd}", dynamic_ncols=True)
    with timed(f"train {rd}", n=len(ids), steps=total):
        while step < total:
            b = [ids[j] for j in batches[step]]
            loss = batch_loss(m, [src[i] for i in b], [tgt[i] for i in b])
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss at step {step}")
            loss.backward()
            nn.utils.clip_grad_norm_(ps, 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            step += 1
            avg = loss.item() if avg is None else 0.98 * avg + 0.02 * loss.item()
            bar.update(1); bar.set_postfix(loss=f"{avg:.3f}", refresh=False)
            if step % CKPT_EVERY == 0 and step < total:
                torch.save({"lora": lora_state(m), "opt": opt.state_dict(), "sched": sched.state_dict(), "step": step}, run / "ckpt.tmp")
                (run / "ckpt.tmp").replace(ck)
    bar.close()
    torch.save(lora_state(m), run / "lora.pt")
    mark_done(run, {"pool": pool, "summaries": summaries, "seed": seed, "human_frac": human_frac, "steps": total, "loss": avg})
    ck.unlink(missing_ok=True)
    del m, opt, ps
    torch.cuda.empty_cache()


def batch_loss(m, src, tgt):
    """Mean loss over the summary tokens only (right padding)."""
    L = max(len(s) + len(t) for s, t in zip(src, tgt))
    x = torch.zeros(len(src), L, dtype=torch.long); a = torch.zeros_like(x); y = torch.full_like(x, -100)
    for j, (s, t) in enumerate(zip(src, tgt)):
        n = len(s) + len(t)
        x[j, :n] = torch.tensor(s + t); a[j, :n] = 1; y[j, len(s):n] = torch.tensor(t)
    dev = m.device
    h = m.model(input_ids=x.to(dev), attention_mask=a.to(dev), use_cache=False)[0][:, :-1]
    y = y[:, 1:].to(dev); keep = y != -100
    return nn.functional.cross_entropy(m.lm_head.head(h[keep]).float(), y[keep])


def left_pad(batch, pad, dev):
    L = max(map(len, batch))
    x = torch.full((len(batch), L), pad, dtype=torch.long); a = torch.zeros_like(x)
    for j, s in enumerate(batch):
        x[j, -len(s):] = torch.tensor(s); a[j, -len(s):] = 1
    return x.to(dev), a.to(dev)


@torch.no_grad()
def sample(m, batch, temps, k, pad, eos, max_new=TGT, top_p=TOP_P):
    """k samples per prompt at each temperature. The prompt is read once, then its cache is repeated.
    Returns [prompt][candidate] -> token ids, ordered by temperature."""
    from transformers import DynamicCache
    x, a = left_pad(batch, pad, m.device)
    n = k * len(temps)
    out = m(input_ids=x, attention_mask=a, position_ids=(a.cumsum(-1) - 1).clamp(min=0), use_cache=True, past_key_values=DynamicCache())
    cache = DynamicCache()
    for i, (kk, vv) in enumerate(zip(out.past_key_values.key_cache, out.past_key_values.value_cache)):
        cache.update(kk.repeat_interleave(n, 0), vv.repeat_interleave(n, 0), i)
    logits, a = out.logits[:, -1].repeat_interleave(n, 0), a.repeat_interleave(n, 0)
    pos = a.sum(-1, keepdim=True)
    del out
    T = torch.tensor([t for t in temps for _ in range(k)], device=m.device).repeat(len(batch))[:, None]
    done, toks = torch.zeros(len(T), dtype=torch.bool, device=m.device), []
    for _ in range(max_new):
        q, ix = (logits.float() / T).softmax(-1).sort(-1, descending=True)
        q[q.cumsum(-1) - q >= top_p] = 0
        z = ix.gather(-1, torch.multinomial(q, 1))[:, 0].masked_fill(done, pad)
        toks.append(z)
        done |= z == eos
        if done.all():
            break
        a = torch.cat([a, a.new_ones(len(a), 1)], 1)
        o = m(input_ids=z[:, None], attention_mask=a, position_ids=pos, past_key_values=cache, use_cache=True)
        cache, logits, pos = o.past_key_values, o.logits[:, -1], pos + 1
    s = torch.stack(toks, 1).tolist()
    return [[c[:c.index(eos)] if eos in c else c for c in s[j * n:(j + 1) * n]] for j in range(len(batch))]


def decode(seqs):
    return [normalize_text(t) for t in tok().batch_decode(seqs, skip_special_tokens=True)]


@torch.no_grad()
def write_summaries(rd, pool, out, seed, rnd, candidates=False):
    """Beam-4 summaries, or 16 sampled candidates per article. Resumable."""
    out = p(out)
    flag = out.with_suffix(".done")
    if flag.exists():
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    have = {r["id"] for r in read_jsonl(out)} if out.exists() else set()
    src = prompts(pool)
    order = sorted(src, key=lambda i: (-len(src[i]), i))
    bs, m = (4 if candidates else 8), load(rd).eval()
    with timed(f"{'candidates' if candidates else 'generate'} {out.name}", n=len(order)):
        for s in tqdm(range(0, len(order), bs), desc=out.stem, dynamic_ncols=True):
            b = order[s:s + bs]
            if all(i in have for i in b):
                continue
            if candidates:
                torch.manual_seed(seed * 1_000_003 + rnd * 10_007 + s)
                rows = [{"id": i, "cands": decode(c)} for i, c in
                        zip(b, sample(m, [src[i] for i in b], TEMPS, K, pad_id(), tok().eos_token_id))]
            else:
                x, a = left_pad([src[i] for i in b], pad_id(), "cuda")
                y = m.generate(input_ids=x, attention_mask=a, num_beams=4, do_sample=False, early_stopping=True,
                               length_penalty=1.0, max_new_tokens=TGT, pad_token_id=pad_id(), eos_token_id=tok().eos_token_id)
                rows = [{"id": i, "summary": t} for i, t in zip(b, decode(y[:, x.shape[1]:]))]
            write_jsonl(out, [r for r in rows if r["id"] not in have], mode="a")
    del m
    torch.cuda.empty_cache()
    flag.write_text("ok")


def starts_bd(summaries):
    return sum((words(s) or [""])[0].startswith("বাংলাদেশ") for s in summaries) / len(summaries)


def test(name, rd, seed, rnd):
    from evaluate import score_run
    out = f"outputs/big/{name}_test.jsonl"
    write_summaries(rd, "test", out, seed, rnd)
    score_run(name, seed, rnd, out)  # no likelihood metrics: they are written for the T5 model
    share = starts_bd([r["summary"] for r in read_jsonl(p(out))])
    copy3 = json.loads(p("results", "system", f"{name}.json").read_text(encoding="utf-8"))["mean_copy3"]
    print(f"[big] {name}: copy3 {100*copy3:.1f}  opens with বাংলাদেশ {100*share:.1f}%", flush=True)
    return share


def base(seed):
    rd, name = f"runs/big/base_s{seed}", f"big_base_s{seed}"
    train(rd, "A", "human", seed)
    share = test(name, rd, seed, 0)
    print(f"[big] health check: {'PASS' if share <= MAX_BD else 'FAIL, do not start the loop'}", flush=True)
    return share <= MAX_BD


def one_round(arm, seed, k):
    pool = pool_for_round(k)
    prev = f"runs/big/base_s{seed}" if k == 1 else f"runs/big/{arm}_s{seed}_G{k-1}"
    stem = f"outputs/big/{'base' if k == 1 else arm}_s{seed}_G{k-1}_on_{pool}"
    if arm == "ruler":
        write_summaries(prev, pool, f"{stem}_cand16.jsonl", seed, k, candidates=True)
        syn = f"{stem}_ruler.jsonl"
        select(f"{stem}_cand16.jsonl", syn, pool, seed, ruler=True)
    else:
        syn = f"{stem}.jsonl"
        write_summaries(prev, pool, syn, seed, k)
    rd = f"runs/big/{arm}_s{seed}_G{k}"
    train(rd, pool, syn, seed, human_frac=FRAC)
    test(f"big_{arm}_s{seed}_G{k}", rd, seed, k)


def main():
    if DATASET != "xlsum":
        raise SystemExit("Set COLLAPSE_DATASET=xlsum first.")
    ap = argparse.ArgumentParser()
    ap.add_argument("what", nargs="+", choices=["base", "mix", "ruler"])
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    if not base(a.seed):
        raise SystemExit("G0 fails the health check in xlsum/big_plan.md.")
    for k in range(1, ROUNDS + 1):
        for arm in [w for w in a.what if w != "base"]:
            one_round(arm, a.seed, k)


if __name__ == "__main__":
    main()
