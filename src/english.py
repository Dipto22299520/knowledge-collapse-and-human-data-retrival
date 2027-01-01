"""The loop on English news summaries with BART-base. Rules: xlsum_en/plan.md

One file with no project imports, so the Colab notebook can carry it (english_colab.ipynb).

  python src/english.py prepare             download XL-Sum English, clean it, draw the pools
  python src/english.py run --seeds 1 2 3   all arms, one process per seed, resumable
  python src/english.py report              the planned tests
  python src/english.py run --checked       the second study: human data last, but checked first (src/checked.py reports it)
  python src/english.py run --full          the third: the same with 2,000 checked summaries instead of about 900
  add --smoke to any of them for a tiny run in its own folder

Only summaries and scores are kept. Models are thrown away once they have written their summaries.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

DATA = ("csebuetnlp/xlsum", "ab04842511fc357feae53281fd104aa3c36dff07")
MODEL = ("facebook/bart-base", "aadd2ab0ae0c8268c7c9693540e9904811f36177")
LABSE = "setu4993/LaBSE"
CFG = dict(data_seed=20261231, test=5000, val=1000, pool=20000, max_source=512, max_target=48,
           batch=32, epochs=3, lr=5e-5, warmup=0.05, clip=1.0, beams=4, gen_batch=128, rounds=5, frac=0.1, boot=1000)
SMOKE = dict(test=64, val=32, pool=320, epochs=1, rounds=2, boot=100)
# sha256 of the pools drawn on the authors' machine: the same articles must be used everywhere
FINGERPRINT = "2a632d5bc1ca25429508f1a46bfb52ea57acf3058cb35482783e07f00607361e"
ARMS = {"mix": "10% human summaries mixed in", "last": "the same 10%, given last",
        "first": "the same 10%, given first (round 1 only)", "main": "no human summaries",
        "checked": "like last, but only the human summaries whose numbers and names are in the article",
        "half": "like last, with as many human summaries as checked, drawn at random (round 1 only)",
        "full": "like last, with equally many human summaries, all of them checked"}
STUDY = "loop"  # or "checked" or "full"
WORK = Path(__file__).resolve().parent.parent / "xlsum_en"


def out(*parts) -> Path:
    f = WORK.joinpath(*parts)
    f.parent.mkdir(parents=True, exist_ok=True)
    return f


def live_file(name) -> Path:
    """Progress and logs change every few seconds, so they stay on the local disk and out of Google Drive."""
    d = Path(tempfile.gettempdir()) / "english_live" / hashlib.sha1(str(WORK).encode()).hexdigest()[:8]
    d.mkdir(parents=True, exist_ok=True)
    return d / name


def write(path: Path, text: str):
    """All or nothing, so a crash never leaves half a file."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    for wait in [0.1] * 50 + [None]:
        try:
            return tmp.replace(path)
        except PermissionError:  # Windows, while another program has the file open for a moment
            if wait is None:
                raise
            time.sleep(wait)


def write_progress(path: Path, text: str):
    """Only feeds the progress bar, so a failure here must never stop the training."""
    try:
        path.write_text(text, encoding="utf-8")
    except OSError:
        pass


def write_summaries(path, d):
    write(path, "".join(json.dumps({"id": int(i), "summary": s}, ensure_ascii=False) + "\n" for i, s in d.items()))


def read_summaries(path) -> dict[int, str]:
    with open(path, encoding="utf-8") as f:
        return {r["id"]: r["summary"] for r in map(json.loads, f)}


# ---------------------------------------------------------------- text and scores

WORD_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")
NUM_RE = re.compile(r"\d+(?:[.,]\d+)*")
NAME_RE = re.compile(r"[^\W_]+(?:['’][^\W_]+)*")


def clean(s) -> str:
    return re.sub(r"\s+", " ", str(s or "")).strip()


def words(s: str) -> list[str]:
    return WORD_RE.findall(s.lower().replace("’", "'"))


def ngrams(t, n):
    return [tuple(t[i : i + n]) for i in range(len(t) - n + 1)]


def numbers(s):
    return [x.replace(",", "") for x in NUM_RE.findall(s)]


def names(s) -> set[str]:
    """Words with a capital letter, except the first word of a sentence. "Newry-based" gives "newry"; "Khan's" gives "khan"."""
    tokens = [NAME_RE.findall(x) for x in re.split(r"(?<=[.!?])\s+", s)]
    return {plain(w) for t in tokens for w in t[1:] if w != w.lower()}


def plain(w):
    return re.sub(r"['’]s$", "", w.lower())


def supported(summary, article) -> bool:
    """The check: every number and every name of the summary is somewhere in the article."""
    return set(numbers(summary)) <= set(numbers(article)) and names(summary) <= {plain(w) for w in NAME_RE.findall(article)}


_scorer = None


def score_one(pred: str, gold: str, article: str) -> dict:
    global _scorer
    if _scorer is None:
        from rouge_score import rouge_scorer
        _scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    r = _scorer.score(gold, pred)
    a3, p3 = set(ngrams(words(article), 3)), ngrams(words(pred), 3)
    pn, gn, an = numbers(pred), set(numbers(gold)), set(numbers(article))
    return {"rouge1": r["rouge1"].fmeasure, "rouge2": r["rouge2"].fmeasure, "rougeL": r["rougeL"].fmeasure,
            "r2_precision": r["rouge2"].precision, "r2_recall": r["rouge2"].recall,
            "copy3": np.mean([g in a3 for g in p3]) if p3 else np.nan,
            "num_precision": np.mean([n in an for n in pn]) if pn else np.nan,
            "num_recall": len(gn & set(pn)) / len(gn) if gn else np.nan,
            "length": len(words(pred))}


def system_scores(summaries) -> dict:
    toks = [words(s) for s in summaries]
    bi = [b for t in toks for b in ngrams(t, 2)]
    return {"distinct2": len(set(bi)) / max(1, len(bi)), "vocab": len({w for t in toks for w in t}),
            "top_opening": Counter(t[0] for t in toks if t).most_common(1)[0][1] / len(toks) if any(toks) else 0.0,
            "empty": sum(not t for t in toks)}


# ---------------------------------------------------------------- data

def near_copies(train: list[str], held: list[str], share=0.5) -> set[int]:
    """Positions of training articles that share at least half of their 5-word runs with one held-out article
    (or that contain half of its runs)."""
    runs = lambda s: {hash(g) for g in ngrams(words(s), 5)}
    where, size = {}, []
    for j, s in enumerate(held):
        r = runs(s)
        size.append(len(r))
        for h in r:
            where.setdefault(h, []).append(j)
    bad = set()
    for i, s in enumerate(train):
        r = runs(s)
        hit = Counter(j for h in r for j in where.get(h, ()))
        if any(n >= share * min(len(r), size[j]) for j, n in hit.items()):
            bad.add(i)
    return bad


def prepare():
    dest = out("data", "pools.parquet")
    if not dest.exists():
        from huggingface_hub import hf_hub_download
        parts = []
        for split, files in {"test": ["test/0000"], "val": ["validation/0000"], "train": ["train/0000", "train/0001"]}.items():
            for f in files:
                d = pd.read_parquet(hf_hub_download(DATA[0], f"english/{f}.parquet", repo_type="dataset", revision=DATA[1]))
                parts.append(d[["summary", "text"]].assign(split=split))
        df = pd.concat(parts, ignore_index=True)
        df["id"] = np.arange(len(df))
        df["summary"], df["text"] = df.summary.map(clean), df.text.map(clean)
        df = df[(df.summary.str.split().str.len() >= 5) & (df.text.str.split().str.len() >= 50)]
        df = df[~df.text.duplicated() & ~df.summary.duplicated()]  # test comes first, so copies leave the training side
        rs = np.random.RandomState(CFG["data_seed"])
        draw = lambda s: df[df.split == s].iloc[rs.permutation(int((df.split == s).sum()))]
        test, val = draw("test")[: CFG["test"]], draw("val")[: CFG["val"]]
        train = draw("train")[: 2 * CFG["pool"] + 3000]
        bad = near_copies(train.text.tolist(), test.text.tolist() + val.text.tolist())
        train = train[[i not in bad for i in range(len(train))]][: 2 * CFG["pool"]]
        assert len(train) == 2 * CFG["pool"]
        n = CFG["pool"]
        d = pd.concat([test.assign(pool="test"), val.assign(pool="val"), train[:n].assign(pool="A"), train[n:].assign(pool="B")])
        d = d.sort_values(["pool", "id"])[["id", "pool", "summary", "text"]].reset_index(drop=True)
        tmp = dest.with_suffix(".tmp")
        d.to_parquet(tmp, index=False)
        tmp.replace(dest)
        print(f"{len(bad)} training articles dropped as near-copies of test or validation articles")
    d = load()
    fp = fingerprint(d)
    print({k: int(v) for k, v in d.pool.value_counts().items()}, "fingerprint", fp[:16])
    if FINGERPRINT and CFG["pool"] == 20000 and fp != FINGERPRINT:
        raise SystemExit("These are not the same articles as in the plan. Stop and tell the author.")


def fingerprint(d) -> str:
    h = hashlib.sha256()
    for r in d.reset_index(drop=True).sort_values(["pool", "id"]).itertuples():
        h.update(f"{r.pool}|{r.id}|{r.summary}|{r.text}\n".encode("utf-8"))
    return h.hexdigest()


def load() -> pd.DataFrame:
    return pd.read_parquet(out("data", "pools.parquet")).set_index("id", drop=False)


# ---------------------------------------------------------------- model

class Lab:
    """Everything one process needs: articles, tokenizer, training, writing, scoring."""

    def __init__(self, tell=print):
        import torch
        from transformers import AutoTokenizer
        self.torch, self.tell = torch, tell
        torch.backends.cuda.matmul.allow_tf32 = True
        self.df = load()
        self.pools = {k: g.id.tolist() for k, g in self.df.groupby("pool")}
        self.tok = AutoTokenizer.from_pretrained(MODEL[0], revision=MODEL[1])
        self.src = {}
        self.sim = None

    def articles(self, ids):
        new = [i for i in ids if i not in self.src]
        if new:
            self.src.update(zip(new, self.tok(self.df.text.loc[new].tolist(), max_length=CFG["max_source"], truncation=True).input_ids))
        return [self.src[i] for i in ids]

    def checked(self, ids):
        """The articles whose human summary passes the check against the part of the article that the model reads."""
        seen = self.tok.batch_decode(self.articles(ids), skip_special_tokens=True, clean_up_tokenization_spaces=False)
        return [i for i, a in zip(ids, seen) if supported(self.df.summary[i], a)]

    def targets(self, texts):
        return self.tok(texts, max_length=CFG["max_target"], truncation=True).input_ids

    def pad(self, seqs, fill):
        x = self.torch.full((len(seqs), max(map(len, seqs))), fill, dtype=self.torch.long)
        for j, s in enumerate(seqs):
            x[j, : len(s)] = self.torch.tensor(s)
        return x

    def batch(self, src, tgt):
        x = self.pad(src, self.tok.pad_token_id)
        a = self.torch.zeros_like(x)
        for j, s in enumerate(src):
            a[j, : len(s)] = 1
        return x.cuda(), a.cuda(), self.pad(tgt, -100).cuda()

    def fresh_model(self):
        """The original BART-base, in fp32, with every generation setting given here and none taken from its defaults."""
        from transformers import AutoModelForSeq2SeqLM, GenerationConfig
        m = AutoModelForSeq2SeqLM.from_pretrained(MODEL[0], revision=MODEL[1]).float().cuda()
        m.generation_config = GenerationConfig(
            num_beams=CFG["beams"], do_sample=False, length_penalty=1.0, early_stopping=True, max_new_tokens=CFG["max_target"],
            min_length=0, no_repeat_ngram_size=0, bos_token_id=0, pad_token_id=1, eos_token_id=2, decoder_start_token_id=2,
            forced_bos_token_id=0, forced_eos_token_id=2)
        return m

    def fit(self, model, ids, target: dict, seed, steps, label, lr=None):
        """Plain cross-entropy, AdamW, 5% warmup, linear decay: the training of the headline study (src/train.py)."""
        torch = self.torch
        np.random.seed(seed), torch.manual_seed(seed), torch.cuda.manual_seed_all(seed)
        src, tgt = self.articles(ids), self.targets([target[i] for i in ids])
        bs, lr = CFG["batch"], lr or CFG["lr"]
        g = torch.Generator().manual_seed(seed)
        order = torch.cat([torch.randperm(len(ids), generator=g) for _ in range(math.ceil(steps * bs / len(ids)) + 1)]).tolist()
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0, fused=True)
        warm = int(CFG["warmup"] * steps)
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: (s + 1) / max(1, warm) if s < warm else max(0.0, (steps - s) / max(1, steps - warm)))
        model.train()
        mean = None
        for step in range(steps):
            idx = order[step * bs : (step + 1) * bs]
            x, a, y = self.batch([src[i] for i in idx], [tgt[i] for i in idx])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(input_ids=x, attention_mask=a, labels=y, use_cache=False).loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), CFG["clip"])
            opt.step(), sched.step()
            if step % 25 == 0 or step == steps - 1:
                v = loss.item()
                if not math.isfinite(v):
                    raise RuntimeError(f"loss is not finite at step {step}")
                mean = v if mean is None else 0.7 * mean + 0.3 * v
                self.tell(f"{label}: training", step + 1, steps, f"loss {mean:.2f}")
        return model

    def write_all(self, model, ids, label) -> dict[int, str]:
        torch = self.torch
        torch.cuda.empty_cache()
        model.eval()
        src = self.articles(ids)
        order = np.argsort([-len(s) for s in src], kind="stable")
        got = {}
        for s in range(0, len(ids), CFG["gen_batch"]):
            idx = order[s : s + CFG["gen_batch"]]
            x, a, _ = self.batch([src[i] for i in idx], [[0]])
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                y = model.generate(input_ids=x, attention_mask=a)
            got.update(zip((ids[i] for i in idx), map(clean, self.tok.batch_decode(y, skip_special_tokens=True))))
            self.tell(f"{label}: writing", len(got), len(ids), "")
        torch.cuda.empty_cache()
        return {i: got[i] for i in ids}

    def human_loss(self, model, ids):
        """Mean loss per token on the human summary of each article."""
        torch, res = self.torch, []
        src, tgt = self.articles(ids), self.targets(self.df.summary.loc[ids].tolist())
        model.eval()
        for s in range(0, len(ids), 64):
            x, a, y = self.batch(src[s : s + 64], tgt[s : s + 64])
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(input_ids=x, attention_mask=a, labels=y, use_cache=False).logits
            nll = torch.nn.functional.cross_entropy(logits.float().transpose(1, 2), y, reduction="none", ignore_index=-100)
            res += (nll.sum(1) / (y != -100).sum(1)).tolist()
        return res

    def similarity(self, a, b):
        """LaBSE cosine."""
        torch = self.torch
        if self.sim is None:
            from transformers import AutoModel, AutoTokenizer
            self.sim = AutoTokenizer.from_pretrained(LABSE), AutoModel.from_pretrained(LABSE).float().cuda().eval()
        tk, md = self.sim

        def embed(texts):
            e = []
            for s in range(0, len(texts), 128):
                t = tk(texts[s : s + 128], padding=True, truncation=True, max_length=128, return_tensors="pt").to("cuda")
                with torch.no_grad():
                    e.append(torch.nn.functional.normalize(md(**t).pooler_output.float(), dim=-1))
            return torch.cat(e)

        return (embed(a) * embed(b)).sum(1).tolist()

    def score(self, name, preds: dict, model=None, info=None):
        """Per-article scores to scores/<name>.csv. Returns the means."""
        ids = list(preds)
        self.tell(f"{name}: scoring", 0, 1, "")
        d = self.df.loc[ids]
        t = pd.DataFrame([score_one(preds[i], g, a) for i, g, a in zip(ids, d.summary, d.text)], index=pd.Index(ids, name="id"))
        t["labse"] = self.similarity([preds[i] for i in ids], d.summary.tolist())
        if model is not None:
            t["loss"] = self.human_loss(model, ids)
        write(out("scores", f"{name}.csv"), t.to_csv())
        return {**t.mean().to_dict(), **system_scores(preds.values()), **(info or {})}


# ---------------------------------------------------------------- the loop

def steps_per_round():
    return math.ceil(CFG["pool"] / CFG["batch"]) * CFG["epochs"]


def human_steps():
    return math.ceil(round(CFG["frac"] * CFG["pool"]) / CFG["batch"]) * CFG["epochs"]


def human_ids(ids, seed):
    """The articles that keep their human summary. The same for every arm of a seed."""
    k = np.random.RandomState(seed * 1000 + 7).choice(len(ids), round(CFG["frac"] * len(ids)), replace=False)
    return {ids[j] for j in k}


def checked_ids(lab, ids, seed):
    """As many human summaries as human_ids(), all of them checked: the same random order, until enough have passed."""
    order = [ids[j] for j in np.random.RandomState(seed * 1000 + 7).permutation(len(ids))]
    n = round(CFG["frac"] * len(ids))
    good = lab.checked(order)[:n]
    assert len(good) == n
    return set(good)


def pool_for(k):
    return "A" if k % 2 == 0 else "B"


def train_round(lab: Lab, arm, seed, own: dict, pool, label):
    """One model, from the original BART, on `own` (summaries by the previous model) and the arm's human summaries."""
    ids, human = lab.pools[pool], lab.df.summary.to_dict()
    total, hs = steps_per_round(), human_steps()
    model = lab.fresh_model()
    if arm == "G0":
        return lab.fit(model, ids, human, seed, total, label)
    if arm == "main":
        return lab.fit(model, ids, own, seed, total, label)
    keep = checked_ids(lab, ids, seed) if arm == "full" else human_ids(ids, seed)
    if arm == "mix":
        return lab.fit(model, ids, {i: human[i] if i in keep else own[i] for i in ids}, seed, total, label)
    real, made = [i for i in ids if i in keep], [i for i in ids if i not in keep]
    if arm in ("checked", "half"):  # fewer human summaries, the same number of steps
        good = lab.checked(real)
        real = good if arm == "checked" else sorted(np.random.RandomState(seed * 1000 + 8).choice(real, len(good), replace=False).tolist())
    stages = [(made, own, total - hs), (real, human, hs)]
    for part, target, n in stages[::-1] if arm == "first" else stages:
        lab.fit(model, part, target, seed, n, label)
    return model


def jobs(seed):
    """Every (arm, round) of one seed, in the order it is run. The planned comparison comes first."""
    R = range(1, CFG["rounds"] + 1)
    if STUDY == "checked":  # starts from the G0 of the first study
        return [*(("checked", k) for k in R), ("half", 1)]
    if STUDY == "full":
        return [("full", k) for k in R]
    return [("G0", 0), *(("mix", k) for k in R), *(("last", k) for k in R), ("first", 1), *(("main", k) for k in R)]


def name_of(arm, seed, k):
    return f"{arm}_s{seed}_G{k}"


def finished(seed, arm, k):
    return out("scores", f"{name_of(arm, seed, k)}.json").exists()


def run_seed(seed):
    """One process. A round that was cut off is trained again; finished rounds are skipped."""
    state = {"last": 0.0}

    def tell(what, n, total, extra):
        if time.time() - state["last"] > 2 or n >= total:
            state["last"] = time.time()
            write_progress(live_file(f"seed{seed}.json"), json.dumps({"what": what, "n": n, "total": total, "extra": extra}))

    lab = Lab(tell)
    for arm, k in jobs(seed):
        name = name_of(arm, seed, k)
        if finished(seed, arm, k):
            continue
        t0 = time.time()
        before = name_of("G0", seed, 0) if k == 1 else name_of(arm, seed, k - 1)
        own = read_summaries(out("summaries", f"{before}_pool.jsonl")) if k else None
        model = train_round(lab, arm, seed, own, pool_for(k), name)
        if k < CFG["rounds"] and arm not in ("first", "half"):
            write_summaries(out("summaries", f"{name}_pool.jsonl"), lab.write_all(model, lab.pools[pool_for(k + 1)], name))
        preds = lab.write_all(model, lab.pools["test"], name)
        write_summaries(out("summaries", f"{name}_test.jsonl"), preds)
        m = lab.score(name, preds, model, {"arm": arm, "seed": seed, "round": k})
        m["minutes"] = round((time.time() - t0) / 60, 2)
        write(out("scores", f"{name}.json"), json.dumps(m, indent=1))  # written last: marks the round as finished
        print(line(m), flush=True)
        del model


def line(m):
    return (f"{m['arm']:5s} seed {m['seed']} G{m['round']}  R1 {100*m['rouge1']:.2f}  R2 {100*m['rouge2']:.2f}  RL {100*m['rougeL']:.2f}  "
            f"semsim {100*m['labse']:.2f}  copied {100*m['copy3']:.1f}%  words {m['length']:.1f}  ({m['minutes']:.1f} min)")


def launch(seeds, workers=3):
    """One process per seed, with a bar each. A process that dies is started again, twice at most."""
    from tqdm.auto import tqdm
    todo = {s: jobs(s) for s in seeds}
    bars = {s: tqdm(total=len(j), desc=f"seed {s}", unit="model") for s, j in todo.items()}
    inner = {s: tqdm(total=1, desc=f"seed {s} now") for s in seeds}
    shown, live, tries, waiting = set(), {}, Counter(), list(seeds)
    flags = [*(["--smoke"] if CFG["pool"] != 20000 else []), *([f"--{STUDY}"] if STUDY != "loop" else [])]
    try:
        while waiting or live:
            while waiting and len(live) < workers:
                s = waiting.pop(0)
                tries[s] += 1
                log = open(live_file(f"seed{s}.log"), "a", encoding="utf-8")
                cmd = [sys.executable, str(Path(__file__).resolve()), "seed", "--seeds", str(s), "--work", str(WORK), *flags]
                live[s] = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
                time.sleep(3)
            time.sleep(1 if "--smoke" in flags else 5)
            for s, j in todo.items():
                for arm, k in j:
                    if (arm, s, k) not in shown and finished(s, arm, k):
                        shown.add((arm, s, k)), bars[s].update(1)
                        tqdm.write(line(json.loads(out("scores", f"{name_of(arm, s, k)}.json").read_text())))
                f = live_file(f"seed{s}.json")
                if s in live and f.exists():
                    try:
                        st = json.loads(f.read_text())
                    except (ValueError, OSError):  # caught in the middle of being replaced
                        continue
                    inner[s].total, inner[s].n = st["total"], st["n"]
                    inner[s].set_description(st["what"], refresh=False), inner[s].set_postfix_str(st["extra"])
            for s, q in list(live.items()):
                if q.poll() is not None:
                    del live[s]
                    if q.returncode:
                        tail = live_file(f"seed{s}.log").read_text(encoding="utf-8", errors="replace")[-1500:]
                        tqdm.write(f"seed {s} stopped:\n{tail}")
                        if tries[s] > 2:
                            raise RuntimeError(f"seed {s} failed {tries[s]} times. The error is above.")
                        waiting.append(s)
        left = [(s, a, k) for s, j in todo.items() for a, k in j if not finished(s, a, k)]
        print("ALL DONE" if not left else f"not finished: {left}")
    finally:
        for q in live.values():
            q.terminate()
        for b in [*bars.values(), *inner.values()]:
            b.close()


# ---------------------------------------------------------------- the planned tests

SHOW = ["copy3", "rouge2", "r2_precision", "r2_recall", "rouge1", "rougeL", "labse", "num_precision", "num_recall", "length", "loss"]


def interval(x):
    """Mean of the per-article differences with a 95% bootstrap interval."""
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    rs = np.random.RandomState(0)
    means = [x[rs.randint(0, len(x), len(x))].mean() for _ in range(CFG["boot"])]
    return float(x.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def changed(rows, sign):
    """The three conditions: predicted sign in every seed, mean over 2x the seed spread, every interval beyond zero."""
    d = np.array([r[0] for r in rows]) * sign
    return bool((d > 0).all() and d.mean() > 2 * (d.max() - d.min()) and all((lo if sign > 0 else -hi) > 0 for _, lo, hi in rows))


def verdicts(res: dict, rise: dict) -> dict:
    """res: the comparisons of report(), metric -> list of (mean, lo, hi) per seed. rise: copy3 points gained G0 -> G5."""
    v = {"H1 copying grows with no human data": changed(res["main G5 - main G1"]["copy3"], 1),
         "H2 ROUGE-2 falls with no human data": changed(res["main G5 - main G1"]["rouge2"], -1),
         "H3 copying grows although 10% human is mixed in": changed(res["mix G5 - mix G1"]["copy3"], 1)}
    r2 = res["last G5 - mix G5"]["rouge2"]
    lower = changed(res["last G5 - mix G5"]["copy3"], -1)
    no_worse = bool(np.mean([r[0] for r in r2]) >= 0 and not any(r[2] < 0 for r in r2))
    better = bool(all(r[0] > 0 for r in r2) and res["last G5 - mix G5"]["rouge2 pooled"][1] > 0)
    v["H4 human last: copying lower than mixing"] = lower
    v["H4 human last: ROUGE-2 no worse than mixing"] = no_worse
    v["H4 human last: ROUGE-2 better than mixing"] = better
    v["human last may be said to stop the copying"] = bool(lower and rise["last"] <= 2)
    v["order matters in round 1 (last copies less than first)"] = changed(res["last G1 - first G1"]["copy3"], -1)
    return v


def report(seeds=(1, 2, 3)):
    R = CFG["rounds"]
    cells = [(a, k) for a, k in jobs(1)]
    missing = [name_of(a, s, k) for a, k in cells for s in seeds if not finished(s, a, k)]
    if missing:
        print(f"{len(missing)} models are still missing, so there is no verdict yet: {missing[:6]} ...")
        return None
    D = {(a, s, k): pd.read_csv(out("scores", f"{name_of(a, s, k)}.csv")).set_index("id") for a, k in cells for s in seeds}
    J = {(a, s, k): json.loads(out("scores", f"{name_of(a, s, k)}.json").read_text()) for a, k in cells for s in seeds}
    df = load()
    test = df[df.pool == "test"]
    lead = lambda t: re.split(r"(?<=[.!?])\s+", t)[0]
    refs = {n: pd.DataFrame([score_one(p, g, a) for p, g, a in zip(ps, test.summary, test.text)]).mean().to_dict() | system_scores(ps)
            for n, ps in {"human": test.summary.tolist(), "first sentence": [lead(t) for t in test.text]}.items()}
    pct = lambda m, v: v if m in ("length", "loss", "vocab", "empty") else 100 * v
    cols = [*SHOW, "distinct2", "vocab", "top_opening", "empty"]
    T = pd.DataFrame([{"arm": n, "round": "", **{m: pct(m, r.get(m, np.nan)) for m in cols}} for n, r in refs.items()]
                     + [{"arm": a, "round": k, **{m: pct(m, np.mean([J[a, s, k][m] for s in seeds])) for m in cols}} for a, k in cells])
    T.to_csv(out("results", "rounds.csv"), index=False)
    print(T.round(2).to_string(index=False))
    res, rows = {}, []
    for a, i, b, j in [("main", R, "main", 1), ("mix", R, "mix", 1), ("last", R, "mix", R), ("last", R, "G0", 0), ("mix", R, "G0", 0),
                       ("main", R, "G0", 0), ("last", 1, "first", 1), ("last", 1, "mix", 1)]:
        key = f"{a} G{i} - {b} G{j}".replace(f"G{R}", "G5").replace("G0 G0", "G0")
        res[key] = {}
        print(f"\n{key}: per seed | all seeds")
        for m in SHOW:
            d = [D[a, s, i][m] - D[b, s, j][m] for s in seeds]
            each, pooled = [interval(x) for x in d], interval(pd.concat(d, axis=1).mean(axis=1))
            res[key][m], res[key][f"{m} pooled"] = each, pooled
            print(f"  {m:13s} " + "  ".join(f"{pct(m, u):+.2f} [{pct(m, v):.2f}, {pct(m, w):.2f}]" for u, v, w in [*each, pooled]))
            rows += [{"comparison": key, "metric": m, "seed": s, "diff": u, "lo": v, "hi": w} for s, (u, v, w) in zip([*seeds, "all"], [*each, pooled])]
    pd.DataFrame(rows).to_csv(out("results", "comparisons.csv"), index=False)
    copy = lambda a, k: 100 * np.mean([J[a, s, k]["copy3"] for s in seeds])
    v = verdicts(res, {a: copy(a, R) - copy("G0", 0) for a in ("main", "mix", "last")})
    write(out("results", "verdict.json"), json.dumps(v, indent=2))
    print()
    for k, x in v.items():
        print(f"{'YES' if x else 'no ':4s} {k}")
    return v


def use(work=None, smoke=False, study="loop"):
    """Choose the folder, the study, and the tiny sizes for a smoke run."""
    global WORK, STUDY
    STUDY = study
    WORK = Path(work) if work else WORK
    if smoke:
        CFG.update(SMOKE)
        WORK = WORK if WORK.name == "smoke" else WORK / "smoke"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["prepare", "run", "seed", "report"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--workers", type=int, default=1, help="seeds trained at the same time")
    ap.add_argument("--work", default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--checked", action="store_true", help="the second study")
    ap.add_argument("--full", action="store_true", help="the third study")
    a = ap.parse_args()
    use(a.work, a.smoke, "full" if a.full else "checked" if a.checked else "loop")
    if a.what == "prepare":
        prepare()
    elif a.what == "seed":
        run_seed(a.seeds[0])
    elif a.what == "run":
        prepare()
        launch(a.seeds, a.workers)
    else:
        if a.checked or a.full:
            raise SystemExit("use src/checked.py")
        report(a.seeds)


if __name__ == "__main__":
    main()
