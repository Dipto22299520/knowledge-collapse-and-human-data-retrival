"""One round of the loop with three LLMs (LoRA): Llama 3.1 8B, Gemma 4 E4B, Qwen 3.5 9B. Rules: llm/plan.md

  python src/llm_loop.py setup                 checks GPU, disk and model access; downloads models and articles
  python src/llm_loop.py speed                 times each model (about 15 minutes) and estimates the whole run
  python src/llm_loop.py run                   Llama, Gemma, Qwen: three trainings each (G0, mix, last)
  python src/llm_loop.py run --arms main       afterwards, if time is left (then: run --seeds 2)
  python src/llm_loop.py status                what is finished
  python src/llm_loop.py report                planned tests -> llm/results/

  --families gemma qwen    only these        --until "2027-01-03 22:00"    starts no new model after this time (this computer's clock)
  --smoke                  tiny models and 64 articles, to see that everything works

Every finished model is saved. After a stop or a crash, run the same command again: it goes on with the model it was working on.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

import english as E

FAMILIES = {"llama": ("meta-llama/Llama-3.1-8B", "d04e592bb4f6aa9cfee91e2e20afa771667e1d4b"),
            "gemma": ("google/gemma-4-E4B", "11b8250ef59eb3ebc5dae7b21144d7b84f2c06dd"),
            "qwen": ("Qwen/Qwen3.5-9B-Base", "68c46c4b3498877f3ef123c856ecfde50c39f404")}  # the slowest comes last
TINY = {"llama": ("HuggingFaceTB/SmolLM2-360M", "f8027fd0eaeea54caa13c31d31b9fdc459c38b49"),  # built like Llama
        "gemma": ("google/gemma-4-E2B", "433813a669639fd7eaa83155828e9000ed357d53"),
        "qwen": ("Qwen/Qwen3.5-0.8B-Base", "dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68")}  # built like Qwen 3.5 9B
C = dict(pool=5000, test=5000, loss=1000, rounds=1, batch=16, epochs=3, checks=2, patience=2, hold=.1, lr=2e-4, warmup=.05, clip=1.0, rank=16, alpha=32, new=64, gen=256)
SMOKE = dict(pool=64, test=32, loss=16, batch=8, gen=16)
LAYERS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
          "in_proj_qkv", "in_proj_z", "out_proj")  # the last three: the linear attention in three of four Qwen layers
PROMPT = "Article:\n{}\n\nSummary in one sentence:"
HEALTH = {"empty": .01, "top_opening": .31, "rouge2": .10}
ROOT = Path(__file__).resolve().parent.parent
WORK = ROOT / "llm"


def out(*parts) -> Path:
    f = WORK.joinpath(*parts)
    f.parent.mkdir(parents=True, exist_ok=True)
    return f


def smoke():
    global WORK, FAMILIES
    WORK, FAMILIES = ROOT / "llm" / "smoke", TINY
    C.update(SMOKE)


# ---------------------------------------------------------------- the model

def lora(base, r, k):
    """A frozen linear layer plus a small trained part, which starts at zero."""
    import torch

    class LoRA(torch.nn.Module):
        def __init__(self):
            super().__init__()
            w = base.weight
            self.base = base
            self.A = torch.nn.Parameter(torch.empty(r, base.in_features, device=w.device, dtype=torch.float32))
            self.B = torch.nn.Parameter(torch.zeros(base.out_features, r, device=w.device, dtype=torch.float32))

        def forward(self, x):
            return self.base(x) + ((x.to(self.A.dtype) @ self.A.T) @ self.B.T).to(x.dtype) * k

        def reset(self, g):
            bound = 1 / math.sqrt(self.A.shape[1])  # the usual LoRA start: kaiming_uniform with a = sqrt(5)
            with torch.no_grad():
                self.A.copy_(torch.rand(self.A.shape, generator=g) * 2 * bound - bound)
                self.B.zero_()
    return LoRA()


def add_lora(model, r, k):
    import torch
    model.requires_grad_(False)
    found = [(n, m) for n, m in model.named_modules() if isinstance(m, torch.nn.Linear) and n.split(".")[-1] in LAYERS]
    for name, m in found:
        parent = model.get_submodule(name.rpartition(".")[0])
        setattr(parent, name.split(".")[-1], lora(m, r, k))
    return [model.get_submodule(n) for n, _ in found]


class Lab:
    """One family on the GPU. The frozen model is loaded once; every round starts with a fresh LoRA."""

    def __init__(self, family, data, model=None, tok=None):
        import torch
        self.torch, self.family, self.data = torch, family, data
        if model is None:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            name, rev = FAMILIES[family]
            tok = AutoTokenizer.from_pretrained(name, revision=rev)
            model = AutoModelForCausalLM.from_pretrained(name, revision=rev, dtype=torch.bfloat16, device_map={"": 0})  # straight to the GPU
            assert model.config.get_text_config()._attn_implementation == "sdpa", "slow attention"
        torch.backends.cuda.matmul.allow_tf32 = True
        self.model, self.tok = model, tok
        self.eos = tok.eos_token_id if family != "gemma" else tok.convert_tokens_to_ids("<eos>")
        self.pad = tok.pad_token_id if tok.pad_token_id is not None else self.eos
        self.parts = add_lora(model, C["rank"], C["alpha"] / C["rank"])
        assert len(self.parts) >= 100 or model.device.type == "cpu", f"only {len(self.parts)} layers found"
        self.device = model.device
        self.micro, self.gen = C["batch"], C["gen"]
        self.src, self.saving = {}, False

    def save_memory(self):
        """Gradient checkpointing: the same gradient with much less memory, about a third slower."""
        self.saving = True
        self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    def overflows(self):
        """Windows does not stop when the GPU memory is full. It goes on in the computer's memory, many times slower."""
        cuda = self.torch.cuda
        if sys.platform != "win32" or self.device.type == "cpu":
            return False
        full = cuda.max_memory_reserved() > .94 * cuda.get_device_properties(0).total_memory
        if full:
            cuda.empty_cache(), cuda.reset_peak_memory_stats()
        return full

    def fresh(self, seed):
        g = self.torch.Generator().manual_seed(seed)
        for m in self.parts:
            m.reset(g)

    def prompts(self, ids):
        for i in ids:
            if i not in self.src:
                self.src[i] = self.tok(PROMPT.format(self.data["text"][i])).input_ids
        return [self.src[i] for i in ids]

    def targets(self, texts):
        return [self.tok(" " + t, add_special_tokens=False).input_ids[: C["new"] - 1] + [self.eos] for t in texts]

    def batch(self, src, tgt):
        """Padded on the left, so that all summaries end at the same place. Returns the inputs and the labels of the last positions."""
        torch, rows = self.torch, [s + t for s, t in zip(src, tgt)]
        width, last = max(map(len, rows)), max(map(len, tgt))
        x = torch.full((len(rows), width), self.pad)
        a, y = torch.zeros_like(x), torch.full((len(rows), last), -100)
        for j, (r, t) in enumerate(zip(rows, tgt)):
            x[j, width - len(r):], a[j, width - len(r):] = torch.tensor(r), 1
            if t:
                y[j, last - len(t):] = torch.tensor(t)
        pos = (a.cumsum(1) - 1).clamp(min=0)
        return [v.to(self.device) for v in (x, a, pos, y)]

    def nll(self, src, tgt):
        """Loss of every summary token (0 where there is none), and how many there are in each row."""
        torch = self.torch
        x, a, pos, y = self.batch(src, tgt)
        with torch.autocast(self.device.type, dtype=torch.bfloat16):
            z = self.model(input_ids=x, attention_mask=a, position_ids=pos, logits_to_keep=y.shape[1] + 1, use_cache=False).logits
        loss = torch.nn.functional.cross_entropy(z[:, :-1].float().transpose(1, 2), y, reduction="none", ignore_index=-100)
        return loss, (y != -100).sum(1)

    def fit(self, ids, target: dict, seed, label, check=(), epochs=None, say=print):
        """Cross-entropy on the summary, AdamW, warmup, linear decay. If the memory is too small, a batch is split; the gradient stays the same.
        With articles to check on: their loss is measured twice per epoch, training stops when it has not improved twice in a row, and the best weights are kept."""
        torch = self.torch
        from tqdm import tqdm
        src, tgt = self.prompts(ids), self.targets([target[i] for i in ids])
        g, batches = torch.Generator().manual_seed(seed), []
        epochs = epochs or C["epochs"]
        for _ in range(epochs):
            order = torch.randperm(len(ids), generator=g).tolist()
            batches += [order[s: s + C["batch"]] for s in range(0, len(ids), C["batch"])]
        steps = len(batches)
        stops = {round(steps * j / (epochs * C["checks"])) for j in range(1, epochs * C["checks"] + 1)} if len(check) else set()
        seen, best = [], None
        weights = [p for m in self.parts for p in (m.A, m.B)]
        opt = torch.optim.AdamW(weights, lr=C["lr"], weight_decay=0.0)
        warm = max(1, int(C["warmup"] * steps))
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else max(0.0, (steps - s) / max(1, steps - warm)))
        self.model.train()
        mean = None
        with tqdm(total=steps, desc=f"{label} training", mininterval=2) as bar:
            for s, idx in enumerate(batches):
                n = sum(len(tgt[i]) for i in idx)
                while True:
                    try:
                        total = 0.0
                        for k in range(0, len(idx), self.micro):
                            part = idx[k: k + self.micro]
                            loss = self.nll([src[i] for i in part], [tgt[i] for i in part])[0].sum() / n
                            loss.backward()
                            total += loss.detach()
                        break
                    except torch.cuda.OutOfMemoryError:
                        loss = None
                        opt.zero_grad(set_to_none=True)
                    torch.cuda.empty_cache()  # outside "except", so that the failed step is really freed
                    if self.micro == 1:
                        if self.saving:
                            raise SystemExit("Not enough GPU memory, even for one article at a time.")
                        self.save_memory()
                        say("GPU memory is full: layers are now computed twice, which needs less memory and more time")
                        continue
                    self.micro = math.ceil(self.micro / 2)
                    say(f"GPU memory is full: batches are now split into parts of {self.micro}")
                if self.micro > 1 and self.overflows():
                    self.micro = math.ceil(self.micro / 2)
                    say(f"GPU memory is full: batches are now split into parts of {self.micro}")
                torch.nn.utils.clip_grad_norm_(weights, C["clip"])
                opt.step(), sched.step(), opt.zero_grad(set_to_none=True)
                bar.update(1)
                if s % 20 == 0 or s == steps - 1:
                    v = float(total)
                    if not math.isfinite(v):
                        raise SystemExit(f"{label}: the loss is not finite at step {s}")
                    mean = v if mean is None else .7 * mean + .3 * v
                    bar.set_postfix(loss=f"{mean:.2f}", checks=" ".join(f"{x:.3f}" for x in seen))
                if s + 1 in stops:
                    seen.append(float(np.mean(self.losses(check, target))))
                    self.model.train()
                    if seen[-1] == min(seen):
                        best = [p.detach().clone() for p in weights]
                    elif len(seen) - 1 - int(np.argmin(seen)) >= C["patience"]:
                        break
        if best:
            with torch.no_grad():
                for p, b in zip(weights, best):
                    p.copy_(b)
            k = int(np.argmin(seen)) + 1
            say(f"{label}: loss on held-out articles {' '.join(f'{x:.3f}' for x in seen)}; kept check {k} ({k / C['checks']:g} epochs)")
        return {"steps": s + 1, "checks": seen, "kept epochs": (int(np.argmin(seen)) + 1) / C["checks"] if seen else epochs}

    def write(self, ids, label) -> dict[int, str]:
        """Greedy summaries."""
        torch = self.torch
        from tqdm import tqdm
        from transformers import GenerationConfig
        torch.cuda.empty_cache()
        self.model.eval()
        how = GenerationConfig(do_sample=False, num_beams=1, max_new_tokens=C["new"], eos_token_id=self.eos, pad_token_id=self.pad, bos_token_id=self.tok.bos_token_id)
        src = self.prompts(ids)
        order, got, s = np.argsort([-len(x) for x in src], kind="stable"), {}, 0
        with tqdm(total=len(ids), desc=f"{label} writing", mininterval=2) as bar:
            while s < len(ids):
                idx = order[s: s + self.gen]
                x, a, _, _ = self.batch([src[i] for i in idx], [[]] * len(idx))
                try:
                    with torch.no_grad(), torch.autocast(self.device.type, dtype=torch.bfloat16):
                        y = self.model.generate(input_ids=x, attention_mask=a, generation_config=how)
                except torch.cuda.OutOfMemoryError:
                    y = None
                if y is None:
                    torch.cuda.empty_cache()
                    if self.gen == 1:
                        raise SystemExit("Not enough GPU memory to write even one summary.")
                    self.gen = math.ceil(self.gen / 2)
                    continue
                for i, t in zip(idx, self.tok.batch_decode(y[:, x.shape[1]:], skip_special_tokens=True)):
                    got[ids[i]] = E.clean(t)
                s += len(idx)
                bar.update(len(idx))
                if self.gen > 1 and self.overflows():
                    self.gen = math.ceil(self.gen / 2)
        torch.cuda.empty_cache()
        return {i: got[i] for i in ids}

    def losses(self, ids, target):
        """Mean loss per token on the given summary of each article."""
        self.model.eval()
        src, tgt, res, n = self.prompts(ids), self.targets([target[i] for i in ids]), [], min(32, 4 * self.micro)  # no gradient: needs far less memory
        with self.torch.no_grad():
            for s in range(0, len(ids), n):
                loss, count = self.nll(src[s: s + n], tgt[s: s + n])
                res += (loss.sum(1) / count).tolist()
        return res


# ---------------------------------------------------------------- the loop

def load_data():
    """Articles as BART read them (its first 512 tokens), and a fixed part of each pool and of the test articles."""
    from transformers import AutoTokenizer
    if not E.out("data", "pools.parquet").exists():
        raise SystemExit("No articles yet. Run first: python src/llm_loop.py setup")
    d = E.load()
    pick = lambda name, n: sorted(d.id[d.pool == name].sample(n, random_state=E.CFG["data_seed"]).tolist())
    pools = {"A": pick("A", C["pool"]), "B": pick("B", C["pool"]), "test": pick("test", C["test"])}
    d = d.loc[[i for p in pools.values() for i in p]]
    tok = AutoTokenizer.from_pretrained(E.MODEL[0], revision=E.MODEL[1])
    cut = tok.batch_decode(tok(d.text.tolist(), max_length=E.CFG["max_source"], truncation=True).input_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    return {"pools": pools, "text": dict(zip(d.id, cut)), "full": d.text.to_dict(), "human": d.summary.to_dict()}


def name_of(family, arm, seed, k):
    return f"{family}_{arm}_s{seed}_G{k}"


def finished(family, arm, seed, k):
    return out("scores", f"{name_of(family, arm, seed, k)}.json").exists()


def jobs(arms):
    """G0 first. Then the arms take turns, so that a stop leaves them at the same round."""
    return [("G0", 0), *((a, k) for k in range(1, C["rounds"] + 1) for a in arms)]


def split(ids, seed):
    """A tenth of the articles is held out. It says when to stop; no human summary outside the training data is used for that."""
    held = set(random.Random(seed).sample(sorted(ids), max(1, round(C["hold"] * len(ids)))))
    return [i for i in ids if i not in held], [i for i in ids if i in held]


def train_round(lab, arm, seed, own, k, label):
    """Returns how long each part was trained."""
    ids, human = lab.data["pools"][E.pool_for(k)], lab.data["human"]
    lab.fresh(seed)
    if arm in ("G0", "main"):
        a, check = split(ids, seed)
        return [lab.fit(a, human if arm == "G0" else own, seed, label, check)]
    keep = E.human_ids(ids, seed)
    (made, made_check), (real, real_check) = split([i for i in ids if i not in keep], seed), split([i for i in ids if i in keep], seed)
    if arm == "mix":
        return [lab.fit(sorted(made + real), {i: human[i] if i in keep else own[i] for i in ids}, seed, label, made_check + real_check)]
    assert arm == "last"
    return [lab.fit(made, own, seed, f"{label} (1 of 2)", made_check), lab.fit(real, human, seed, f"{label} (2 of 2, human)", real_check)]


def score(lab, preds):
    ids, text, human = list(preds), lab.data["full"], lab.data["human"]
    t = pd.DataFrame([E.score_one(preds[i], human[i], text[i]) for i in ids], index=pd.Index(ids, name="id"))
    t["bad_number"] = [float(not set(E.numbers(preds[i])) <= set(E.numbers(text[i]))) for i in ids]
    some = ids[:: max(1, len(ids) // C["loss"])]  # only described, not tested, so a third of the articles is enough
    t["loss"] = pd.Series(lab.losses(some, human), index=some)
    return t


def healthy(m):
    return m["empty"] <= HEALTH["empty"] * C["test"] and m["top_opening"] <= HEALTH["top_opening"] and m["rouge2"] >= HEALTH["rouge2"]


def run(families, arms, seeds, until, check=True):
    for f in out("scores", "x").parent.glob("*.json"):
        m = json.loads(f.read_text())
        if (m.get("model"), m.get("pool")) != (FAMILIES[m["family"]][0], C["pool"]):
            raise SystemExit(f"{f} comes from another model or another number of articles. Move llm/scores and llm/summaries away first.")
    data = load_data()
    for seed in seeds:
        for family in families:
            todo = [(a, k) for a, k in jobs(arms) if not finished(family, a, seed, k)]
            if not todo:
                continue
            lab = None
            for arm, k in todo:
                if until and datetime.now() >= until:
                    return print(f"It is {datetime.now():%H:%M}: no new model is started after {until}. Finished models are saved.")
                g0 = out("scores", f"{name_of(family, 'G0', seed, 0)}.json")
                if check and k and not healthy(json.loads(g0.read_text())):
                    print(f"{family} FAILED the health check after G0 and is stopped: {g0}", flush=True)
                    break
                t0, name = time.time(), name_of(family, arm, seed, k)
                lab = lab or Lab(family, data)
                before = name_of(family, "G0" if k == 1 else arm, seed, k - 1)
                own = E.read_summaries(out("summaries", f"{before}_pool.jsonl")) if k else None
                parts = train_round(lab, arm, seed, own, k, name)
                if k < C["rounds"]:
                    E.write_summaries(out("summaries", f"{name}_pool.jsonl"), lab.write(data["pools"][E.pool_for(k + 1)], name))
                preds = lab.write(data["pools"]["test"], name)
                E.write_summaries(out("summaries", f"{name}_test.jsonl"), preds)
                t = score(lab, preds)
                E.write(out("scores", f"{name}.csv"), t.to_csv())
                m = {**t.mean().to_dict(), **E.system_scores(preds.values()), "family": family, "arm": arm, "seed": seed, "round": k,
                     "model": FAMILIES[family][0], "pool": C["pool"], "training": parts, "minutes": round((time.time() - t0) / 60, 1), "micro": lab.micro}
                E.write(out("scores", f"{name}.json"), json.dumps(m, indent=1))  # written last: marks the model as finished
                print(line(m), flush=True)
            if lab:
                lab.model = lab.parts = None
                lab.torch.cuda.empty_cache()
    print("ALL DONE")


def line(m):
    return (f"{m['family']:5s} {m['arm']:4s} seed {m['seed']} G{m['round']}  R2 {100 * m['rouge2']:.1f}  copied {100 * m['copy3']:.1f}%  new numbers {100 * m['bad_number']:.1f}%  "
            f"diversity {100 * m['distinct2']:.1f}%  words {m['length']:.1f}  loss {m['loss']:.2f}  ({m['minutes']} min)")


def status():
    done = sorted(out("scores", "x").parent.glob("*.json"))
    for f in done:
        print(line(json.loads(f.read_text())))
    print(f"{len(done)} models finished")


# ---------------------------------------------------------------- before the run

def setup(families):
    import torch
    from huggingface_hub import HfApi, snapshot_download
    if not torch.cuda.is_available():
        raise SystemExit("PyTorch sees no GPU. Install it for your CUDA version: https://pytorch.org/get-started/locally")
    g = torch.cuda.get_device_properties(0)
    print(f"GPU: {g.name}, {g.total_memory / 1e9:.0f} GB; torch {torch.__version__}; free disk {shutil.disk_usage(ROOT).free / 1e9:.0f} GB (about 100 are needed)")
    torch.zeros(1).cuda()  # fails here, and not hours later, if this torch does not know the GPU
    for f in families:
        try:
            HfApi().auth_check(FAMILIES[f][0])
        except Exception as e:
            raise SystemExit(f"No access to {FAMILIES[f][0]} ({type(e).__name__}).\n1. Open https://huggingface.co/{FAMILIES[f][0]} and accept the licence.\n"
                             "2. Make a read token: https://huggingface.co/settings/tokens\n3. Run: hf auth login\n"
                             "While you wait for the approval: python src/llm_loop.py setup --families gemma qwen")
    E.prepare()
    for f in families:
        print(f"downloading {FAMILIES[f][0]}")
        snapshot_download(FAMILIES[f][0], revision=FAMILIES[f][1], allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt", "*.jinja"])
    load_data()
    print("READY")


def speed(families, arms):
    """Times real training steps and real writing. Nothing is saved."""
    data, hours = load_data(), np.zeros(2)
    ids = data["pools"]["A"]
    for f in families:
        lab = Lab(f, data)
        lab.fresh(1)
        n = min(len(ids), 20 * C["batch"])
        lab.fit(ids[: C["batch"] * 3], data["human"], 1, f"{f} warm-up", epochs=1)
        t0 = time.time()
        lab.fit(ids[:n], data["human"], 1, f, epochs=1)
        train = (time.time() - t0) / n
        m = min(len(ids), 2 * C["gen"])
        t0 = time.time()
        lab.write(ids[:m], f)
        write = (time.time() - t0) / m
        todo = [(a, k) for a, k in jobs(arms) if not finished(f, a, 1, k)]
        texts = sum(C["test"] + C["pool"] * (k < C["rounds"]) for _, k in todo)
        # training stops between check 1 + patience and the last epoch; each check costs a third of a training step per article
        few, many = (1 + C["patience"]) / C["checks"], C["epochs"]
        total = np.array([(len(todo) * (C["pool"] * ((1 - C["hold"]) * e + C["hold"] * e * C["checks"] / 3) + C["loss"] / 3) * train + texts * write) / 3600 for e in (few, many)])
        hours += total
        peak = lab.torch.cuda.max_memory_allocated() / 1e9
        print(f"{f}: {1 / train:.1f} articles/s in training, {1 / write:.0f}/s in writing, {peak:.0f} GB at most -> {len(todo)} trainings = {total[0]:.1f} to {total[1]:.1f} hours", flush=True)
        lab.model = lab.parts = None
        lab.torch.cuda.empty_cache(), lab.torch.cuda.reset_peak_memory_stats()
        del lab
    print(f"The whole run: {hours[0]:.1f} to {hours[1]:.1f} hours")


# ---------------------------------------------------------------- results

TESTS = [("M1 one round is enough to copy more, although human data is mixed in", "copy3", "mix", "G0", 1), ("M2 human data last copies less than mixed in", "copy3", "last", "mix", -1),
         ("M3 human data last invents more numbers", "bad_number", "last", "mix", 1)]


def last_round(family, seed=1):
    """The last round that both arms finished."""
    return max([0] + [k for k in range(1, C["rounds"] + 1) if all(finished(family, a, seed, k) for a in ("mix", "last"))])


def passed(d, sign):
    u, lo, hi = d
    return bool(u * sign > 0 and (lo if sign > 0 else -hi) > 0)


def report():
    done = [json.loads(f.read_text()) for f in sorted(out("scores", "x").parent.glob("*.json"))]
    if not done:
        raise SystemExit("No model is finished yet.")
    C["rounds"] = max(C["rounds"], *(m["round"] for m in done))
    T = pd.DataFrame(done)
    T.to_csv(out("results", "rounds.csv"), index=False)
    print("\n".join(line(m) for m in done))
    read = lambda f, a, k: pd.read_csv(out("scores", f"{name_of(f, a, 1, 0 if a == 'G0' else k)}.csv")).set_index("id")
    res = {"round used": {}, "tests": {t[0]: {} for t in TESTS}, "ROUGE-2, human last minus mixed in (described only)": {}}
    for f in FAMILIES:
        k = res["round used"][f] = last_round(f)
        if not k:
            print(f"{f}: not finished")
            continue
        for name, metric, a, b, sign in TESTS:
            x, y = read(f, a, k)[metric], read(f, b, k)[metric]
            d = E.interval(x - y)
            res["tests"][name][f] = {"diff": d, "passes": passed(d, sign)}
        d = res["ROUGE-2, human last minus mixed in (described only)"][f] = E.interval(read(f, "last", k).rouge2 - read(f, "mix", k).rouge2)
        print(f"{f}: ROUGE-2, human last minus mixed in: {100 * d[0]:+.1f} [{100 * d[1]:+.1f}, {100 * d[2]:+.1f}] (described only)")
    for name, r in res["tests"].items():
        r["holds for the LLMs we tried"] = len(r) == len(FAMILIES) and all(v["passes"] for v in r.values())
        print(f"\n{name}: {'holds in all three families' if r['holds for the LLMs we tried'] else 'does NOT hold in all three families (or some are missing)'}")
        for f in FAMILIES:
            if f in r:
                u, lo, hi = (100 * v for v in r[f]["diff"])
                print(f"  {f:5s} {'yes' if r[f]['passes'] else 'no '} {u:+.1f} [{lo:+.1f}, {hi:+.1f}] points")
    E.write(out("results", "verdict.json"), json.dumps(res, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["setup", "speed", "run", "status", "report"])
    ap.add_argument("--families", nargs="+", choices=list(FAMILIES), default=list(FAMILIES))
    ap.add_argument("--arms", nargs="+", choices=["mix", "last", "main"], default=["mix", "last"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[1])
    ap.add_argument("--until", type=datetime.fromisoformat)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        smoke()
    if a.cmd == "run":
        run(a.families, a.arms, a.seeds, a.until, check=not a.smoke)
    else:
        {"setup": lambda: setup(a.families), "speed": lambda: speed(a.families, a.arms), "status": status, "report": report}[a.cmd]()
