"""What else changes when human data comes last? Stock phrases, numbers that are not in the article, diversity.

Not planned: written on 1 January 2027, after the English scores and some English outputs had been read. Descriptive only.
python src/side_effects.py  ->  results/side_effects.csv, results/side_effects_diffs.csv
"""
import json
import random
import re
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import common as B
import english as E

SEEDS = (1, 2, 3)
STUDY = {  # text functions, length of a "phrase", word pairs per model for an equal-size diversity score
    "bangla": {"words": B.words, "numbers": B.numbers, "n": 3, "pairs": 30000},
    "english": {"words": E.words, "numbers": E.numbers, "n": 4, "pairs": 60000}}


def files(study):
    if study == "bangla":
        f = lambda a, s, k: B.p("outputs", "fresh", f"fresh_{'base' if a == 'G0' else a}_s{s}_G{k}.jsonl")
        cells = [("G0", 0), *[(a, k) for a in ("mix", "last") for k in range(1, 6)]]
    else:
        f = lambda a, s, k: E.out("summaries", f"{a}_s{s}_G{k}_test.jsonl")
        cells = [("G0", 0), *[(a, k) for a in ("main", "mix", "last") for k in range(1, 6)], ("first", 1)]
        cells += [c for c in [*[("checked", k) for k in range(1, 6)], ("half", 1), *[("full", k) for k in range(1, 6)]] if all(f(c[0], s, c[1]).exists() for s in SEEDS)]
    return cells, f


def texts(study):
    if study == "bangla":
        d = B.load_clean().loc[B.load_split("fresh")]
        return d.text.to_dict(), d.summary.to_dict()
    d = E.load()
    d = d[d.pool == "test"]
    return d.text.to_dict(), d.summary.to_dict()


WORDS = {"two": "2", "three": "3", "four": "4", "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10", "eleven": "11", "twelve": "12"}
VAGUE = ("dozen", "dozens", "hundreds", "thousands", "millions")


def new_word_number(summary, article) -> bool:
    """A number written as a word that the article has neither as a word nor in digits. English only. "One" is left out: it is mostly a pronoun.
    Counts a correct tally too ("two men", when the article names two men), so read it as a comparison between models."""
    w, a = (set(re.findall(r"[a-z]+|\d+", t.lower())) for t in (summary, article))
    return any(x in w and x not in a and n not in a for x, n in WORDS.items()) or any(x in w and x not in a for x in VAGUE)


def measure(job):
    study, arm, seed, k, path = job
    cfg, (article, human) = STUDY[study], texts(study)
    out = human if arm == "human" else E.read_summaries(path)
    assert set(out) == set(article), (job, len(out))
    ids = sorted(out)
    toks = {i: cfg["words"](out[i]) for i in ids}
    phrases = {i: set(E.ngrams(toks[i], cfg["n"])) for i in ids}
    used = Counter(x for s in phrases.values() for x in s)
    stock = {x for x, c in used.items() if c >= 0.01 * len(ids)}
    top, n_top = min(used.items(), key=lambda x: (-x[1], x[0]))  # ties: the first in the alphabet
    rows = []
    for i in ids:
        have, nums = set(cfg["words"](article[i])), cfg["numbers"](out[i])
        name = word = np.nan  # Bangla has no capital letters, and we have no list of its number words
        if study == "english":
            name = float(not E.names(out[i]) <= {E.plain(w) for w in E.NAME_RE.findall(article[i])})
            word = float(new_word_number(out[i], article[i]))
        known = set(cfg["numbers"](article[i]))
        bad = float(any(x not in known for x in nums))
        rows.append({"id": i, "bad_number": bad, "word_number": word, "any_number": max(bad, word) if word == word else np.nan, "bad_name": name, "has_number": float(bool(nums)),
                     "new_words": np.mean([w not in have for w in toks[i]]) if toks[i] else 0.0, "stock": float(bool(phrases[i] & stock)),
                     "stuck": float(max(Counter(E.ngrams(toks[i], 2)).values(), default=0) >= 3)})  # the same word pair three times
    random.Random(0).shuffle(ids)
    pairs = [x for i in ids for x in E.ngrams(toks[i], 2)]
    assert len(pairs) >= cfg["pairs"], (job, len(pairs))
    extra = {"distinct2": len(set(pairs)) / len(pairs), "distinct2_equal": len(set(pairs[:cfg["pairs"]])) / cfg["pairs"],
             "top_share": n_top / len(ids), "top": " ".join(top), "repeated": 1 - len(set(out.values())) / len(out)}
    return (study, arm, seed, k), pd.DataFrame(rows).set_index("id"), extra


def main():
    jobs = []
    for study in STUDY:
        cells, f = files(study)
        jobs += [(study, "human", 0, 0, None)] + [(study, a, s, k, f(a, s, k)) for a, k in cells for s in SEEDS]
    with ProcessPoolExecutor(6) as ex:
        got = {key: (d, x) for key, d, x in ex.map(measure, jobs)}
    T = pd.DataFrame([{"study": s, "arm": a, "seed": z, "round": k, **(100 * d.mean()).to_dict(), **{m: (v if m == "top" else 100 * v) for m, v in x.items()}}
                      for (s, a, z, k), (d, x) in got.items()])
    T.to_csv(B.p("results", "side_effects.csv"), index=False)
    print(T.drop(columns=["seed", "top"]).groupby(["study", "arm", "round"], sort=False).mean().round(1).to_string())
    print(T[T["round"].isin([0, 5])][["study", "arm", "seed", "top_share", "top"]].round(1).to_string(index=False))
    rows = []
    for study in STUDY:
        for a, b in ((("last", 5), ("mix", 5)), (("last", 5), ("G0", 0)), (("mix", 5), ("G0", 0))):
            for m in ("bad_number", "new_words", "stuck"):
                d = [got[study, a[0], s, a[1]][0][m] - got[study, b[0], s, b[1]][0][m] for s in SEEDS]
                for s, x in zip([*SEEDS, "all"], [*d, pd.concat(d, axis=1).mean(axis=1)]):
                    u, lo, hi = E.interval(x)
                    rows.append({"study": study, "a": f"{a[0]} G{a[1]}", "b": f"{b[0]} G{b[1]}", "metric": m, "seed": s, "diff": 100 * u, "lo": 100 * lo, "hi": 100 * hi})
    R = pd.DataFrame(rows)
    R.to_csv(B.p("results", "side_effects_diffs.csv"), index=False)
    print(R.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
