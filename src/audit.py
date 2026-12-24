"""Step 0 (plan section 4): clean, deduplicate and audit the dataset.

Writes:
  data/clean.parquet      id, category, text, summary (normalized, deduplicated)
  data/audit.json         all numbers
  data/audit.md           readable report + Gate 0 verdict
  data/handcheck_50.csv   50 random pairs for the hand check
"""
from __future__ import annotations

import json
import time
import zlib
from collections import defaultdict

import numpy as np
import pandas as pd

from common import (
    ROOT, load_config, normalize_text, p, sentences, words, numbers, ngrams,
)

cfg = load_config()
rng_seed = cfg["data"]["split_seed"]


def minhash_near_dups(texts: list[str], ids: list[int], thr: float, k=5, nperm=64, bands=16):
    """Return clusters (lists of ids) of near-duplicate articles (Jaccard of word k-shingles >= thr)."""
    P = (1 << 61) - 1
    rs = np.random.RandomState(12345)
    a = rs.randint(1, 1 << 30, size=nperm, dtype=np.int64).astype(np.uint64)
    b = rs.randint(0, 1 << 30, size=nperm, dtype=np.int64).astype(np.uint64)
    rows = nperm // bands
    shingles = []
    buckets = defaultdict(list)
    for idx, t in enumerate(texts):
        w = words(t)
        sh = {zlib.crc32(" ".join(w[i : i + k]).encode("utf-8")) for i in range(max(1, len(w) - k + 1))}
        shingles.append(sh)
        x = np.fromiter(sh, dtype=np.uint64)
        # (a*x + b) mod 2^32-ish; uint64 overflow wraps, fine for hashing
        sig = ((x[None, :] * a[:, None] + b[:, None]) >> np.uint64(16)).min(axis=1)
        for bi in range(bands):
            key = (bi, sig[bi * rows : (bi + 1) * rows].tobytes())
            buckets[key].append(idx)
    parent = list(range(len(texts)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    checked = set()
    for members in buckets.values():
        if len(members) < 2:
            continue
        m0 = members[0]
        for m in members[1:]:
            pair = (m0, m) if m0 < m else (m, m0)
            if pair in checked:
                continue
            checked.add(pair)
            s1, s2 = shingles[pair[0]], shingles[pair[1]]
            j = len(s1 & s2) / max(1, len(s1 | s2))
            if j >= thr:
                parent[find(pair[1])] = find(pair[0])
    clusters = defaultdict(list)
    for i in range(len(texts)):
        clusters[find(i)].append(ids[i])
    return [sorted(c) for c in clusters.values() if len(c) > 1], len(checked)


def pct(x):
    return round(100.0 * float(x), 2)


def main():
    t0 = time.time()
    A = {}  # audit numbers
    raw = pd.read_csv(p(cfg["data"]["raw_csv"]))
    raw.insert(0, "id", np.arange(len(raw)))
    A["raw_rows"] = len(raw)
    A["columns"] = raw.columns.tolist()[1:]
    A["missing"] = {c: int(raw[c].isna().sum()) for c in ["category", "summary", "text"]}

    print("normalizing ...", flush=True)
    raw["text"] = [normalize_text(x) for x in raw["text"]]
    raw["summary"] = [normalize_text(x) for x in raw["summary"]]
    raw["category"] = raw["category"].fillna("unknown")

    empty = (raw.text.str.len() == 0) | (raw.summary.str.len() == 0)
    A["empty_after_normalize"] = int(empty.sum())
    df = raw[~empty].copy()

    # ---- exact duplicates (after normalization)
    A["exact_dup_pairs"] = int(df.duplicated(["text", "summary"]).sum())
    dup_text = df.duplicated("text")
    A["exact_dup_articles"] = int(dup_text.sum())
    df = df[~dup_text].copy()
    A["dup_summaries_remaining"] = int(df.duplicated("summary").sum())

    # ---- near duplicates
    print("near-duplicate search ...", flush=True)
    clusters, ncand = minhash_near_dups(df.text.tolist(), df.id.tolist(), cfg["data"]["near_dup_jaccard"])
    drop = {i for c in clusters for i in c[1:]}  # keep lowest id per cluster
    A["near_dup_clusters"] = len(clusters)
    A["near_dup_removed"] = len(drop)
    A["near_dup_candidates_checked"] = ncand
    A["near_dup_examples"] = clusters[:10]
    df = df[~df.id.isin(drop)].copy()
    A["clean_rows"] = len(df)

    # ---- lengths (words)
    df["text_words"] = df.text.map(lambda s: len(words(s)))
    df["sum_words"] = df.summary.map(lambda s: len(words(s)))
    df["sum_sents"] = df.summary.map(lambda s: len(sentences(s)))

    def desc(col):
        s = df[col]
        return {"median": float(s.median()), "p95": float(s.quantile(0.95)), "mean": round(float(s.mean()), 1),
                "min": int(s.min()), "max": int(s.max())}

    A["article_words"] = desc("text_words")
    A["summary_words"] = desc("sum_words")
    A["summary_sentences"] = desc("sum_sents")
    A["summary_ends_with_danda_pct"] = pct(df.summary.str.endswith("।").mean())
    A["summary_multi_sentence_pct"] = pct((df.sum_sents > 1).mean())

    # ---- tokens, truncation, <unk>
    print("tokenizing ...", flush=True)
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(cfg["model_name"], use_fast=cfg["use_fast_tokenizer"])
    unk = tok.unk_token_id
    tl, sl, tunk, sunk = [], [], 0, 0
    ttot = stot = 0
    texts, sums = df.text.tolist(), df.summary.tolist()
    for i in range(0, len(df), 2000):
        ti = tok(texts[i : i + 2000], add_special_tokens=True).input_ids
        si = tok(sums[i : i + 2000], add_special_tokens=True).input_ids
        for x in ti:
            tl.append(len(x)); tunk += sum(1 for t in x if t == unk); ttot += len(x)
        for x in si:
            sl.append(len(x)); sunk += sum(1 for t in x if t == unk); stot += len(x)
    df["text_tokens"], df["sum_tokens"] = tl, sl
    A["article_tokens"] = desc("text_tokens")
    A["summary_tokens"] = desc("sum_tokens")
    msl = cfg["lengths"]["max_source_len"]
    A["articles_truncated_pct"] = pct((df.text_tokens > msl).mean())
    A["unk_pct_articles"] = round(100.0 * tunk / ttot, 4)
    A["unk_pct_summaries"] = round(100.0 * sunk / stot, 4)
    p95 = float(np.percentile(sl, 95))
    A["max_target_len_recommended"] = int(np.ceil(p95 / 8) * 8)
    A["summaries_over_recommended_pct"] = pct((df.sum_tokens > A["max_target_len_recommended"]).mean())

    # ---- copying / extractiveness
    print("copy statistics ...", flush=True)
    from rouge_score import rouge_scorer

    rs = rouge_scorer.RougeScorer(["rougeL"], lang="bengali", use_stemmer=False)
    strip = lambda s: s.strip().rstrip("।!?.").strip()
    verbatim, lead_exact, lead_rl, novel, bi_in, num_ok, num_any = [], [], [], [], [], [], []
    for t, s in zip(texts_clean := df.text.tolist(), df.summary.tolist()):
        verbatim.append(strip(s) in t)
        sents = sentences(t)
        first = sents[0] if sents else ""
        lead_exact.append(strip(s) == strip(first))
        lead_rl.append(rs.score(first, s)["rougeL"].fmeasure)
        tw, sw = set(words(t)), words(s)
        novel.append(sum(w not in tw for w in sw) / max(1, len(sw)))
        tb = set(ngrams(words(t), 2)); sb = ngrams(sw, 2)
        bi_in.append(sum(b in tb for b in sb) / len(sb) if sb else np.nan)
        sn, tn = numbers(s), set(numbers(t))
        if sn:
            num_any.append(True)
            num_ok.append(sum(n in tn for n in sn) / len(sn))
        else:
            num_any.append(False)
    df["verbatim"] = verbatim
    df["lead_exact"] = lead_exact
    df["lead_rougeL"] = lead_rl
    df["novel_word_frac"] = novel
    A["copy_rate_verbatim_pct"] = pct(np.mean(verbatim))
    A["lead1_exact_pct"] = pct(np.mean(lead_exact))
    A["lead1_rougeL_ge_0.8_pct"] = pct(np.mean(np.array(lead_rl) >= 0.8))
    A["lead1_rougeL_mean"] = round(float(np.mean(lead_rl)), 4)
    A["summary_novel_word_frac_mean"] = round(float(np.mean(novel)), 4)
    A["summary_novel_word_frac_median"] = round(float(np.median(novel)), 4)
    A["summary_bigrams_in_article_mean"] = round(float(np.nanmean(bi_in)), 4)
    A["summaries_with_numbers_pct"] = pct(np.mean(num_any))
    A["summary_numbers_found_in_article_mean"] = round(float(np.mean(num_ok)), 4) if num_ok else None
    A["category_counts"] = df.category.value_counts().to_dict()

    # ---- Gate 0
    A["gate0_rule"] = "FAIL if more than 50% of summaries appear word for word in the article"
    A["gate0_pass"] = bool(A["copy_rate_verbatim_pct"] <= 50.0)
    A["seconds"] = round(time.time() - t0, 1)

    cols = ["id", "category", "text", "summary"] + [c for c in ["orig_split"] if c in df.columns]
    if "orig_split" in df.columns:
        A["clean_rows_by_official_split"] = df.orig_split.value_counts().to_dict()
    out = df[cols].reset_index(drop=True)
    out.to_parquet(p("data", "clean.parquet"), index=False)
    with open(p("data", "audit.json"), "w", encoding="utf-8") as f:
        json.dump(A, f, ensure_ascii=False, indent=2)

    # ---- hand-check sample
    hs = df.sample(50, random_state=rng_seed)
    hc = pd.DataFrame({
        "id": hs.id, "category": hs.category, "summary": hs.summary,
        "article_start": hs.text.str.slice(0, 600),
        "verbatim_copy": hs.verbatim, "lead1_rougeL": hs.lead_rougeL.round(3),
        "label(good/copied/wrong/broken)": "", "note": "",
    })
    hc.to_csv(p("data", "handcheck_50.csv"), index=False, encoding="utf-8-sig")

    write_report(A)
    print(json.dumps({k: v for k, v in A.items() if k not in ("category_counts", "near_dup_examples")},
                     ensure_ascii=False, indent=1))


def write_report(A):
    L = []
    L.append("# Data audit (plan section 4)\n")
    L.append(f"Dataset: `{cfg['data']['raw_csv']}` ({cfg['data'].get('source', 'Kaggle hasanmoni/bengali-text-summarization')}). "
             "All text passed through `csebuetnlp/normalizer` first. Lengths in words use the project word regex; "
             f"tokens use the `{cfg['model_name']}` tokenizer (slow).\n")
    L.append("## Rows\n")
    L.append("| Step | Rows |\n|---|---|")
    L.append(f"| Raw | {A['raw_rows']:,} |")
    L.append(f"| Missing values (category / summary / text) | {A['missing']['category']} / {A['missing']['summary']} / {A['missing']['text']} |")
    L.append(f"| Removed: empty after normalizing | {A['empty_after_normalize']} |")
    L.append(f"| Removed: exact duplicate articles | {A['exact_dup_articles']} (of which identical pairs: {A['exact_dup_pairs']}) |")
    L.append(f"| Removed: near-duplicate articles (Jaccard ≥ {cfg['data']['near_dup_jaccard']}, word 5-grams) | {A['near_dup_removed']} in {A['near_dup_clusters']} clusters |")
    L.append(f"| **Clean** | **{A['clean_rows']:,}** |")
    L.append(f"\nDuplicate summaries left after dedup (same headline, different article): {A['dup_summaries_remaining']}\n")
    L.append("## Length\n")
    L.append("| | median | 95th pct | mean | max |\n|---|---|---|---|---|")
    for k, name in [("article_words", "Article, words"), ("article_tokens", "Article, tokens"),
                    ("summary_words", "Summary, words"), ("summary_tokens", "Summary, tokens"),
                    ("summary_sentences", "Summary, sentences")]:
        d = A[k]
        L.append(f"| {name} | {d['median']:g} | {d['p95']:g} | {d['mean']:g} | {d['max']} |")
    L.append(f"\n- Articles cut at {cfg['lengths']['max_source_len']} tokens: **{A['articles_truncated_pct']}%**")
    L.append(f"- `<unk>` share: articles {A['unk_pct_articles']}%, summaries {A['unk_pct_summaries']}%")
    L.append(f"- Recommended max summary length (95th pct tokens, rounded up to ×8): **{A['max_target_len_recommended']}** "
             f"({A['summaries_over_recommended_pct']}% of summaries are longer)")
    L.append(f"- Summaries with more than one sentence: {A['summary_multi_sentence_pct']}%; ending with '।': {A['summary_ends_with_danda_pct']}%\n")
    L.append("## Copying\n")
    L.append("| Check | Value |\n|---|---|")
    L.append(f"| **Copy rate:** summary appears word for word in the article | **{A['copy_rate_verbatim_pct']}%** |")
    L.append(f"| Summary is exactly the first sentence | {A['lead1_exact_pct']}% |")
    L.append(f"| Summary vs first sentence ROUGE-L ≥ 0.8 | {A['lead1_rougeL_ge_0.8_pct']}% |")
    L.append(f"| Mean ROUGE-L, summary vs first sentence | {A['lead1_rougeL_mean']} |")
    L.append(f"| Share of summary words not in the article (mean / median) | {A['summary_novel_word_frac_mean']} / {A['summary_novel_word_frac_median']} |")
    L.append(f"| Share of summary bigrams found in the article (mean) | {A['summary_bigrams_in_article_mean']} |")
    L.append(f"| Summaries containing a number | {A['summaries_with_numbers_pct']}% |")
    L.append(f"| Of those numbers, share found in the article (mean) | {A['summary_numbers_found_in_article_mean']} |")
    L.append("\n## Categories (clean)\n")
    L.append("| Category | Rows |\n|---|---|")
    for k, v in A["category_counts"].items():
        L.append(f"| {k} | {v:,} |")
    L.append("\n## Gate 0\n")
    L.append(f"Rule: {A['gate0_rule']}.\n")
    L.append(f"Result: copy rate {A['copy_rate_verbatim_pct']}% → **{'PASS' if A['gate0_pass'] else 'FAIL'}**\n")
    L.append("## Still to do by hand\n")
    L.append(f"- [ ] Licence: {cfg['data'].get('licence', 'read it on the Kaggle page (not checked by script)')}.")
    L.append("- [ ] Hand check: label the 50 pairs in `data/handcheck_50.csv`.\n")
    p("data", "audit.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
