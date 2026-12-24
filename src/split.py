"""Split the clean data once with a fixed seed and save the IDs (plan section 2).

Also builds the word-frequency table used for rare/medium/common word groups,
from HUMAN summaries of pools A and B only.
"""
from __future__ import annotations

import json
from collections import Counter

import numpy as np

from common import load_config, load_clean, p, content_words, POOLS

cfg = load_config()


def main():
    out = p("data", "splits")
    if (out / "test.txt").exists():
        raise SystemExit("Splits already exist. They are fixed once; refusing to overwrite. Delete data/splits/ by hand only if you mean it.")
    df = load_clean()
    ids = np.array(sorted(df.id.tolist()))
    rng = np.random.RandomState(cfg["data"]["split_seed"])
    rng.shuffle(ids)
    official = "orig_split" in df.columns  # XL-Sum: keep the published test and validation sets
    if official:
        by = {s: [i for i in ids.tolist() if df.at[i, "orig_split"] == s] for s in ("test", "val", "train")}
        cfg["data"]["pools"] = {**cfg["data"]["pools"], "test": len(by["test"]), "val": len(by["val"])}
        ids = np.array(by["test"] + by["val"] + by["train"])
    sizes = cfg["data"]["pools"]
    need = sum(sizes.values())
    if need > len(ids):
        raise SystemExit(f"Need {need} rows, have {len(ids)}")
    out.mkdir(parents=True, exist_ok=True)
    start, info = 0, {}
    for name in ["test", "val", "A", "B", "C"]:
        part = sorted(ids[start : start + sizes[name]].tolist())
        start += sizes[name]
        (out / f"{name}.txt").write_text("\n".join(map(str, part)), encoding="utf-8")
        info[name] = len(part)
    reserve = sorted(ids[start:].tolist())
    (out / "reserve.txt").write_text("\n".join(map(str, reserve)), encoding="utf-8")
    info["reserve"] = len(reserve)

    # disjointness check
    sets = {n: set(map(int, (out / f"{n}.txt").read_text().split())) for n in POOLS}
    for i, a in enumerate(POOLS):
        for b in POOLS[i + 1 :]:
            assert not (sets[a] & sets[b]), f"pools {a} and {b} overlap"

    # word counts from human summaries of A + B
    ab = sorted(sets["A"] | sets["B"])
    cnt = Counter(w for s in df.loc[ab, "summary"] for w in content_words(s))
    with open(p("data", "word_counts.json"), "w", encoding="utf-8") as f:
        json.dump(dict(cnt.most_common()), f, ensure_ascii=False)
    wg = cfg["eval"]["word_groups"]
    test_tokens = [w for s in df.loc[sorted(sets["test"]), "summary"] for w in content_words(s)]
    grp = Counter("rare" if cnt[w] <= wg["rare_max"] else "common" if cnt[w] >= wg["common_min"] else "medium" for w in test_tokens)
    info["vocab_AB_summaries"] = len(cnt)
    info["test_gold_word_tokens_by_group"] = dict(grp)
    (out / "info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
