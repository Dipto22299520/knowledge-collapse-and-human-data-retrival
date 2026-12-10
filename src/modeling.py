"""Model loading, tokenized-article cache, batched generation with live metric bars."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from tqdm.auto import tqdm

from common import load_clean, load_config, normalize_text, p

cfg = load_config()


@lru_cache(maxsize=1)
def tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(cfg["model_name"], use_fast=cfg["use_fast_tokenizer"])


def max_target_len() -> int:
    v = cfg["lengths"]["max_target_len"]
    if v is None:
        raise SystemExit("config.yaml lengths.max_target_len is null: set it from data/audit.json first.")
    return int(v)


def load_model(path: str | None = None):
    from transformers import AutoModelForSeq2SeqLM
    m = AutoModelForSeq2SeqLM.from_pretrained(path or cfg["model_name"])
    return m.cuda()


_ART_CACHE: dict[int, list[int]] = {}


def article_ids(ids: list[int]) -> list[list[int]]:
    """Token ids of normalized articles, truncated to max_source_len. Cached on disk per article."""
    cache_path = p("data", "tok", f"articles_{cfg['lengths']['max_source_len']}.pt")
    if not _ART_CACHE and cache_path.exists():
        _ART_CACHE.update(torch.load(cache_path))
    missing = [i for i in ids if i not in _ART_CACHE]
    if missing:
        df = load_clean()
        tok = tokenizer()
        L = cfg["lengths"]["max_source_len"]
        for s in tqdm(range(0, len(missing), 1000), desc="tokenize articles", leave=False):
            chunk = missing[s : s + 1000]
            enc = tok(df.loc[chunk, "text"].tolist(), max_length=L, truncation=True).input_ids
            _ART_CACHE.update(zip(chunk, enc))
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache_path.with_suffix(".tmp")
        torch.save(_ART_CACHE, tmp)
        tmp.replace(cache_path)
    return [_ART_CACHE[i] for i in ids]


def gen_kwargs(decode: str = "beam") -> dict:
    g = cfg["generation"]
    if decode == "sample":
        return dict(do_sample=True, top_p=0.95, top_k=0, num_beams=1, max_new_tokens=max_target_len())
    return dict(num_beams=g["num_beams"], do_sample=False, length_penalty=g["length_penalty"],
                early_stopping=g["early_stopping"], max_new_tokens=max_target_len())


@torch.no_grad()
def generate(model, ids: list[int], desc="generate", decode="beam", bs=None, live=None, on_batch=None):
    """Generate summaries for article ids. Returns {id: text}.

    live: optional callable(batch_ids, batch_texts) -> dict of running means, shown on the tqdm bar.
    on_batch: optional callable(batch_ids, batch_texts) called after each batch (for resumable writing).
    """
    tok = tokenizer()
    bs = bs or cfg["generation"]["batch_size"]
    enc = article_ids(ids)
    order = np.argsort([-len(e) for e in enc], kind="stable")  # long first: OOM shows up early
    model.eval()
    out = {}
    bar = tqdm(range(0, len(ids), bs), desc=desc, dynamic_ncols=True)
    kw = gen_kwargs(decode)
    for s in bar:
        idx = order[s : s + bs]
        batch = [enc[i] for i in idx]
        L = max(len(b) for b in batch)
        x = torch.full((len(batch), L), tok.pad_token_id, dtype=torch.long)
        a = torch.zeros_like(x)
        for j, b in enumerate(batch):
            x[j, : len(b)] = torch.tensor(b)
            a[j, : len(b)] = 1
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y = model.generate(input_ids=x.cuda(), attention_mask=a.cuda(), **kw)
        texts = [normalize_text(t) for t in tok.batch_decode(y, skip_special_tokens=True)]
        bids = [ids[i] for i in idx]
        out.update(zip(bids, texts))
        if on_batch:
            on_batch(bids, texts)
        if live:
            bar.set_postfix(live(bids, texts), refresh=False)
    return out


class LiveScorer:
    """Running means of ROUGE-1/2/L, LaBSE (semsim) and BERTScore for a tqdm postfix."""

    def __init__(self, golds: dict[int, str], semantic=None):
        from metrics import score_one
        self.score_one = score_one
        self.golds = golds
        self.sem = semantic
        self.acc = {k: [] for k in ("R1", "R2", "RL", "semsim", "bertsc")}

    def __call__(self, bids, texts):
        g = [self.golds[i] for i in bids]
        for t, gg in zip(texts, g):
            s = self.score_one(t, gg)
            self.acc["R1"].append(s["rouge1"]); self.acc["R2"].append(s["rouge2"]); self.acc["RL"].append(s["rougeL"])
        if self.sem is not None:
            sc = self.sem.score(texts, g)
            self.acc["semsim"] += sc["labse"]; self.acc["bertsc"] += sc["bertscore"]
        return {k: f"{100*np.nanmean(v):.2f}" for k, v in self.acc.items() if v}

    def means(self) -> dict:
        names = {"R1": "rouge1", "R2": "rouge2", "RL": "rougeL", "semsim": "labse", "bertsc": "bertscore"}
        return {names[k]: float(np.nanmean(v)) for k, v in self.acc.items() if v}
