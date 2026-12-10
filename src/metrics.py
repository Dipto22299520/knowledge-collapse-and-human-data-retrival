"""Metrics (plan section 7).

Per article: rouge1/2/L F1, rare/medium/common word recall, number accuracy and
recall, 3-gram copy share, length, empty, repetition, LaBSE cosine, BERTScore F1.
Per system: distinct-2, vocabulary size, share of summaries with a shared first 3 words.
"""
from __future__ import annotations

import json
from collections import Counter
from functools import lru_cache

import numpy as np

from common import content_words, load_config, ngrams, numbers, p, words

cfg = load_config()
PER_ARTICLE = ["rouge1", "rouge2", "rougeL", "recall_rare", "recall_medium", "recall_common",
               "num_precision", "num_recall", "copy3", "length", "empty", "rep3"]
SEMANTIC = ["labse", "bertscore"]


@lru_cache(maxsize=1)
def _rouge():
    from rouge_score import rouge_scorer  # csebuetnlp multilingual version
    return rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], lang="bengali", use_stemmer=False)


@lru_cache(maxsize=1)
def word_counts() -> dict:
    path = p("data", "word_counts.json")
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def word_group(w: str, counts=None) -> str:
    counts = word_counts() if counts is None else counts
    wg = cfg["eval"]["word_groups"]
    c = counts.get(w, 0)
    return "rare" if c <= wg["rare_max"] else "common" if c >= wg["common_min"] else "medium"


def score_one(pred: str, gold: str, article: str | None = None, counts=None) -> dict:
    pred, gold = pred or "", gold or ""
    r = _rouge().score(gold, pred) if pred.strip() else None
    out = {
        "rouge1": r["rouge1"].fmeasure if r else 0.0,
        "rouge2": r["rouge2"].fmeasure if r else 0.0,
        "rougeL": r["rougeL"].fmeasure if r else 0.0,
    }
    pw = words(pred)
    pset = set(pw)
    gold_types = set(content_words(gold))
    for g in ("rare", "medium", "common"):
        tgt = {w for w in gold_types if word_group(w, counts) == g}
        out[f"recall_{g}"] = (len(tgt & pset) / len(tgt)) if tgt else np.nan
    pn = numbers(pred)
    gn = set(numbers(gold))
    if article is not None:
        an = set(numbers(article))
        out["num_precision"] = (sum(n in an for n in pn) / len(pn)) if pn else np.nan
        a3 = set(ngrams(words(article), 3))
        p3 = ngrams(pw, 3)
        out["copy3"] = (sum(x in a3 for x in p3) / len(p3)) if p3 else np.nan
    else:
        out["num_precision"] = np.nan
        out["copy3"] = np.nan
    out["num_recall"] = (len(gn & set(pn)) / len(gn)) if gn else np.nan
    out["length"] = len(pw)
    out["empty"] = float(len(pw) == 0)
    p3 = ngrams(pw, 3)
    out["rep3"] = (1 - len(set(p3)) / len(p3)) if p3 else 0.0
    return out


def system_metrics(preds: list[str]) -> dict:
    toks = [words(x) for x in preds]
    bi = [b for t in toks for b in ngrams(t, 2)]
    first3 = [tuple(t[:3]) for t in toks if len(t) >= 3]
    c3 = Counter(first3)
    return {
        "distinct2": len(set(bi)) / len(bi) if bi else 0.0,
        "vocab_size": len({w for t in toks for w in t}),
        "shared_first3": (sum(1 for f in first3 if c3[f] > 1) / len(preds)) if preds else 0.0,
        "empty_share": float(np.mean([len(t) == 0 for t in toks])) if toks else 0.0,
    }


class Semantic:
    """LaBSE cosine + BERTScore F1 (mBERT). Loaded lazily on GPU.
    Warning (plan): BERTScore stays high even when facts are wrong. Never use it alone."""

    def __init__(self, device="cuda", labse=True, bertscore=True):
        self.device = device
        self._labse = None
        self._bs = None
        self.use_labse, self.use_bs = labse, bertscore

    def labse(self, preds, golds):
        if not self.use_labse:
            return [np.nan] * len(preds)
        import torch
        if self._labse is None:
            # LaBSE as a plain HF model: pooler_output, L2-normalized (same embeddings as sentence-transformers' LaBSE)
            from transformers import AutoModel, AutoTokenizer
            name = "setu4993/LaBSE"
            self._labse = (AutoTokenizer.from_pretrained(name), AutoModel.from_pretrained(name).to(self.device).eval())
        tk, md = self._labse
        texts = list(preds) + list(golds)
        embs = []
        with torch.no_grad():
            for s in range(0, len(texts), 128):
                b = tk(texts[s : s + 128], padding=True, truncation=True, max_length=128, return_tensors="pt").to(self.device)
                e = torch.nn.functional.normalize(md(**b).pooler_output.float(), dim=-1)
                embs.append(e.cpu().numpy())
        e = np.concatenate(embs)
        n = len(preds)
        sims = (e[:n] * e[n:]).sum(1)
        return [float(s) if pr.strip() else 0.0 for s, pr in zip(sims, preds)]

    def bertscore(self, preds, golds):
        if not self.use_bs:
            return [np.nan] * len(preds)
        if self._bs is None:
            from bert_score import BERTScorer
            self._bs = BERTScorer(lang="bn", device=self.device)  # bert-base-multilingual-cased, layer 9
        safe = [x if x.strip() else "." for x in preds]
        _, _, f = self._bs.score(safe, list(golds), batch_size=64, verbose=False)
        return [float(v) if pr.strip() else 0.0 for v, pr in zip(f.tolist(), preds)]

    def score(self, preds, golds) -> dict:
        return {"labse": self.labse(preds, golds), "bertscore": self.bertscore(preds, golds)}


def bootstrap_ci(diff: np.ndarray, n=None, seed=0, alpha=0.05):
    """95% bootstrap interval of the mean of per-article differences."""
    n = n or cfg["eval"]["bootstrap_samples"]
    diff = diff[~np.isnan(diff)]
    rs = np.random.RandomState(seed)
    means = [diff[rs.randint(0, len(diff), len(diff))].mean() for _ in range(n)]
    return float(diff.mean()), float(np.percentile(means, 100 * alpha / 2)), float(np.percentile(means, 100 * (1 - alpha / 2)))
