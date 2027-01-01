"""LLM judges through OpenRouter. Rules: llm_judge/plan.md

  python src/llm_judge.py cost               counts calls and estimates the price; sends nothing
  python src/llm_judge.py check              texts with known answers, validation articles only
  python src/llm_judge.py run                the 1,000 test articles per language
  python src/llm_judge.py readers            the 80 articles of our readers (only on the computer with human_eval/key.csv)
  python src/llm_judge.py report             planned tests and agreement -> llm_judge/results.json

The key is read from .env in the project folder (never committed) or from the variable OPENROUTER_API_KEY.
To run on another computer: "pack" writes llm_judge/tasks.jsonl (article texts, never commit it). Copy it to the same folder there.
It then needs no other data, and only: pip install numpy pandas pyyaml requests tqdm
Every answer is saved at once: a stopped run goes on where it was. Spending stops at --limit dollars, all runs together.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd

import common as B
import english as E
import human_eval as H
import side_effects as S

URL = "https://openrouter.ai/api/v1/chat/completions"
JUDGES = {  # dollars per million tokens in and out, 1 January 2027; efforts: reasoning settings, lowest first
    "gemini": {"model": "google/gemini-3.5-flash-lite", "price": (.30, 2.50), "efforts": ["minimal", "low", "medium"], "extra": {"temperature": 0}},
    "haiku": {"model": "anthropic/claude-haiku-5.5", "price": (.10, .50), "efforts": ["none", "low", "medium"], "extra": {}},
    "nano": {"model": "openai/gpt-5.4-nano", "price": (.20, 1.25), "efforts": ["none", "low", "medium"], "extra": {}}}
MAIN, RESERVE = ("gemini", "nano"), "haiku"
SYSTEMS = {"bangla": [("G0", 0), ("mix", 5), ("last", 5)], "english": [("G0", 0), ("main", 5), ("mix", 5), ("last", 5), ("full", 5)]}
N, N_CHECK, SEED = 1000, 120, 20270101
NEEDED = {"first": .90, "number": .80, "other": .90}
TESTS = [("L1 the loop lowers quality (Bangla)", "bangla", "quality", "mix", "G0", -1), ("L2 human last better than mixed in (Bangla)", "bangla", "quality", "last", "mix", 1),
         ("L3 the loop lowers quality (English)", "english", "quality", "mix", "G0", -1), ("L4 checked human last better than mixed in (English)", "english", "quality", "full", "mix", 1),
         ("L5 human last teaches the model to invent (English)", "english", "true", "last", "G0", -1), ("L6 the check helps against that (English)", "english", "true", "full", "last", 1)]
ALSO = [("bangla", "true", "last", "mix"), ("bangla", "true", "mix", "G0"), ("english", "true", "full", "mix"), ("english", "quality", "full", "last"), ("english", "quality", "last", "mix"),
        ("english", "quality", "main", "G0"), ("bangla", "main", "last", "mix"), ("english", "main", "full", "mix"), ("english", "main", "mix", "G0")]

RULES = """You will get one {kind} and several one-sentence {what} written for it. Judge every {one} on its own.

Use only the article. Do not use your own knowledge, even if you know that a statement is right.

For every {one} give:
1. "unsupported": the shortest part of the {one} that the article does not state or that contradicts the article, copied word for word. Use "" if everything is supported.
2. "true": true only if everything the {one} says is in the article. One wrong, reversed or missing fact makes it false.
3. "main_news": true if the {one} gives the main news of the article.
4. "quality": how good it is as a {use}, from 1 to 5:
   5 = very good: states the main news clearly, in natural language
   4 = good: small problems only
   3 = fair: picks up a minor point, or the wording is a little odd
   2 = poor: the main news is hard to understand, or there are serious language errors
   1 = very poor: not usable

Give two equally good texts the same score. Do not reward length. Ignore small spacing and font errors. The order of the texts means nothing.
Answer with JSON only, one entry for every letter."""
WORDING = {"bangla": {"kind": "Bangla news article", "what": "headlines", "one": "headline", "use": "newspaper headline"},
           "english": {"kind": "English news article", "what": "summaries", "one": "summary", "use": "one-sentence news summary"}}
SCHEMA = {"type": "object", "additionalProperties": False, "required": ["ratings"], "properties": {"ratings": {"type": "array", "items": {
    "type": "object", "additionalProperties": False, "required": ["id", "unsupported", "true", "main_news", "quality"],
    "properties": {"id": {"type": "string"}, "unsupported": {"type": "string"}, "true": {"type": "boolean"}, "main_news": {"type": "boolean"}, "quality": {"type": "integer"}}}}}}


# ---------------------------------------------------------------- what is rated

def task(set_, lang, i, article, texts, rng, seed=0):
    """One call. texts: system -> text. Identical texts appear once."""
    shown = sorted({t.strip() for t in texts.values()})
    rng.shuffle(shown)
    return {"set": set_, "lang": lang, "id": str(i), "seed": seed, "article": article, "shown": shown, "where": {a: shown.index(t.strip()) for a, t in texts.items()}}


def test_tasks():
    out = []
    for lang, cells in SYSTEMS.items():
        article, human = S.texts(lang)
        _, f = S.files(lang)
        got = {(a, s): E.read_summaries(f(a, s, k)) for a, k in cells for s in S.SEEDS}
        rng = random.Random(f"{SEED} {lang}")
        for n, i in enumerate(rng.sample(sorted(human), N)):
            s = S.SEEDS[n % 3]
            out.append(task("test", lang, i, article[i], {"human": human[i], **{a: got[a, s][i] for a, _ in cells}}, rng, s))
    return out


def reader_tasks():
    """Exactly the texts that our two readers see."""
    key = pd.read_csv(B.p("human_eval", "key.csv")).drop_duplicates(["article_id", "system"])
    df, out = B.load_clean(), {s: H.headlines(s) for s in S.SEEDS}
    rng, tasks = random.Random(f"{SEED} readers"), []
    for i, g in key.groupby("article_id"):
        s = int(g.seed.iloc[0])
        tasks.append(task("readers", "bangla", i, df.loc[i, "text"], {"human": df.loc[i, "summary"], **{k: v[i] for k, v in out[s].items()}}, rng, s))
    return tasks


def other_number(text, article, rng):
    """The text with its first number changed to one of the same length that the article does not contain. None if it has no number."""
    m = re.search(r"\d+", text)
    if not m:
        return None
    zero = ord("০") if "০" <= m.group()[0] <= "৯" else ord("0")
    have = set(re.findall(r"\d+", article))
    for _ in range(200):
        new = "".join(chr(zero + d) for d in [rng.randint(1, 9), *(rng.randint(0, 9) for _ in m.group()[1:])])
        if new not in have:
            return text[:m.start()] + new + text[m.end():]
    return None


def sentences(text):
    return [x.strip() for x in re.split(r"(?<=[.!?])\s+|(?<=।)\s*", text.replace("\n", " ")) if x.strip()]


def check_tasks():
    """Half of the articles test a true sentence, half a sentence with a changed number. All also get another article's human summary."""
    d = E.load()
    d = d[d.pool == "val"]
    b = B.load_clean().loc[B.load_split("val")]
    out = []
    for lang, df in (("bangla", b), ("english", d)):
        rng = random.Random(f"{SEED} check {lang}")
        ids, made = rng.sample(df.id.tolist(), len(df)), {"first": [], "number": []}
        for n, i in enumerate(ids):
            a, sent = df.text[i], [x for x in sentences(df.text[i]) if 5 <= len(x.split()) <= 40]
            kind = "first" if len(made["first"]) <= len(made["number"]) else "number"
            if not sent or len(made[kind]) >= N_CHECK // 2:
                continue
            known = sent[0] if kind == "first" else next((t for t in (other_number(x, a, rng) for x in sent[:6]) if t), None)
            if known:
                made[kind].append(task("check", lang, i, a, {kind: known, "other": df.summary[ids[n - 1]], "human": df.summary[i]}, rng))
        assert all(len(v) == N_CHECK // 2 for v in made.values()), (lang, {k: len(v) for k, v in made.items()})
        out += made["first"] + made["number"]
    return out


BUILD = {"check": check_tasks, "test": test_tasks}


def tasks(set_):
    """From the packed file if there is one, else from the article and summary files."""
    f = B.p("llm_judge", "tasks.jsonl")
    if f.exists():
        return [t for t in saved(f) if t["set"] == set_]
    if not B.p("data", "clean.parquet").exists() and BUILD[set_] in (check_tasks, test_tasks):
        raise SystemExit("The article texts are not here. Copy tasks.jsonl into the folder llm_judge.")
    return BUILD[set_]()


def pack():
    f = B.p("llm_judge", "tasks.jsonl")
    f.unlink(missing_ok=True)
    lines = [json.dumps(t, ensure_ascii=False) for make in BUILD.values() for t in make()]
    f.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{len(lines)} articles, {f.stat().st_size / 1e6:.1f} MB: {f}")


# ---------------------------------------------------------------- asking

def messages(t):
    w = WORDING[t["lang"]]
    body = f"ARTICLE:\n{t['article'].strip()}\n\n{w['what'].upper()}:\n" + "\n".join(f"{chr(65 + n)}. {x or '(no text)'}" for n, x in enumerate(t["shown"]))
    return [{"role": "system", "content": RULES.format(**w)}, {"role": "user", "content": body}]


def parse(text, n):
    """The ratings in the order shown. Raises if one is missing or out of range."""
    d = json.loads(re.search(r"\{.*\}", text, re.S).group())["ratings"]
    got = {str(x["id"]).strip().strip(".").upper(): x for x in d}
    out = [got[chr(65 + k)] for k in range(n)]
    assert len(d) == n and all(x["true"] in (True, False) and x["main_news"] in (True, False) and x["quality"] in (1, 2, 3, 4, 5) for x in out)
    return [{"true": bool(x["true"]), "main": bool(x["main_news"]), "quality": int(x["quality"]), "unsupported": str(x["unsupported"])} for x in out]


def read_key():
    for f in (B.p(".env"), B.p("openrouter_key.txt")):
        m = re.search(r"sk-or-[\w-]+", f.read_text(encoding="utf-8-sig")) if f.exists() else None
        if m:
            return m.group()
    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not key:
        raise SystemExit("No key. Put OPENROUTER_API_KEY=... into the file .env in the project folder.")
    return key


def ask(judge, effort, t, key):
    """One answer and its price. Asks again after an error, up to four times."""
    import requests
    j, spent, why = JUDGES[judge], 0.0, ""
    body = {"model": j["model"], "messages": messages(t), "max_tokens": 4000, "reasoning": {"effort": effort}, "usage": {"include": True}, **j["extra"],
            "provider": {"data_collection": "deny", "require_parameters": True},
            "response_format": {"type": "json_schema", "json_schema": {"name": "ratings", "strict": True, "schema": SCHEMA}}}
    for n in range(4):
        try:
            r = requests.post(URL, headers={"Authorization": f"Bearer {key}"}, json=body, timeout=180)
            if r.status_code in (400, 401, 402, 403, 404):  # asking again will not help
                raise SystemExit(f"{judge}: {r.status_code} {r.text[:400]}")
            r.raise_for_status()
            d = r.json()
            spent += float((d.get("usage") or {}).get("cost") or 0)
            return {"ratings": parse(d["choices"][0]["message"]["content"], len(t["shown"])), "cost": spent, "model": d.get("model"),
                    "tokens": [d["usage"]["prompt_tokens"], d["usage"]["completion_tokens"]]}
        except Exception as e:  # not SystemExit
            why = f"{type(e).__name__}: {str(e)[:200]}"
            time.sleep(2 ** n * 2)
    return {"error": why, "cost": spent}


def raw(judge, effort, set_):
    return B.p("llm_judge", "raw", f"{set_}_{judge}_{effort}.jsonl")


def saved(f):
    return [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines() if x.strip()] if f.exists() else []


def total_spent():
    return sum(r["cost"] for f in B.p("llm_judge", "raw").glob("*.jsonl") for r in saved(f))


def rate(judge, effort, tasks, set_, limit, workers=16):
    f = raw(judge, effort, set_)
    f.parent.mkdir(parents=True, exist_ok=True)
    done = {(r["lang"], r["id"]) for r in saved(f) if "ratings" in r}
    todo, spent = [t for t in tasks if (t["lang"], t["id"]) not in done], [total_spent()]
    if not todo:
        return
    from tqdm import tqdm
    key, lock, stop = read_key(), threading.Lock(), threading.Event()

    def one(t):
        if stop.is_set() or spent[0] >= limit:  # at most one answer per worker can still arrive after the limit
            stop.set()
            return None
        a = ask(judge, effort, t, key)
        with lock:
            spent[0] += a["cost"]
            out.write(json.dumps({**{k: t[k] for k in ("set", "lang", "id", "seed", "where")}, **a}, ensure_ascii=False) + "\n")
            out.flush()
        return a
    with f.open("a", encoding="utf-8") as out, ThreadPoolExecutor(workers) as ex, tqdm(total=len(todo), desc=f"{set_} {judge} {effort}") as bar:
        for job in as_completed([ex.submit(one, t) for t in todo]):
            try:
                got = job.result()
            except SystemExit:
                stop.set()
                raise
            if got:
                bar.update(1), bar.set_postfix(dollars=f"{spent[0]:.2f}")
    bad = [r for r in saved(f) if "error" in r and (r["lang"], r["id"]) not in {(x["lang"], x["id"]) for x in saved(f) if "ratings" in x}]
    if stop.is_set():
        raise SystemExit(f"Stopped: ${spent[0]:.2f} spent, the limit is ${limit}. To go on, run the same command with a higher --limit.")
    if bad:
        raise SystemExit(f"{len(bad)} calls failed (last: {bad[-1]['error']}). Run the same command again to go on.")


# ---------------------------------------------------------------- results

def table(judge, effort, set_):
    """One row per article and system. Later answers never replace earlier ones."""
    rows, seen = [], set()
    for r in saved(raw(judge, effort, set_)):
        if "ratings" not in r or (r["lang"], r["id"]) in seen:
            continue
        seen.add((r["lang"], r["id"]))
        rows += [{"lang": r["lang"], "id": r["id"], "seed": r["seed"], "system": a, "position": n, **r["ratings"][n]} for a, n in r["where"].items()]
    return pd.DataFrame(rows).astype({"true": float, "main": float, "quality": float})


def passes(d):
    """The known answers of the check: share right per language and kind, and whether that is enough."""
    right = {lang: {k: float((g[g.system == k]["true"] == (k == "first")).mean()) for k in NEEDED} for lang, g in d.groupby("lang")}
    return right, all(v[k] >= NEEDED[k] for v in right.values() for k in NEEDED)


def chosen():
    f = B.p("llm_judge", "check.json")
    if not f.exists():
        raise SystemExit("Run the check first: python src/llm_judge.py check")
    c = json.loads(f.read_text(encoding="utf-8"))["chosen"]
    if len(c) < 2:
        raise SystemExit(f"Only {len(c)} judge(s) passed the check, two are needed: {c}")
    return c


def check(limit):
    res = {"chosen": {}, "tried": []}
    for judge in [*MAIN, RESERVE]:
        if len(res["chosen"]) == 2:
            break
        for effort in JUDGES[judge]["efforts"]:
            rate(judge, effort, tasks("check"), "check", limit)
            d = table(judge, effort, "check")
            right, ok = passes(d)
            own = {lang: {m: float(g[g.system == "human"][m].mean()) for m in ("true", "quality")} for lang, g in d.groupby("lang")}
            res["tried"].append({"judge": judge, "effort": effort, "right": right, "passes": ok, "own human summary": own})
            print(f"{judge} {effort}: {'PASSES' if ok else 'fails'} {right}", flush=True)
            if ok:
                res["chosen"][judge] = effort
                break
        B.p("llm_judge", "check.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"chosen: {res['chosen']}; ${total_spent():.2f} spent so far")


def compare(d, lang, metric, a, b):
    w = d[d.lang == lang].pivot(index="id", columns="system", values=metric)
    return E.interval(w[a] - w[b])


def verdict(rows, sign):
    """rows: (mean, lo, hi) of each judge."""
    ok = [u * sign > 0 and (lo if sign > 0 else -hi) > 0 for u, lo, hi in rows]
    return "holds" if all(ok) else "mixed" if any(ok) else "does not hold"


def agree(x, y):
    return {m: {"kappa": H.kappa(x[m], y[m], m == "quality"), "same": float((x[m] == y[m]).mean()), "n": len(x)} for m in ("true", "main", "quality")}


def report():
    pick = chosen()
    got = {j: table(j, e, "test") for j, e in pick.items()}
    for j, d in got.items():
        n = d.groupby("lang").id.nunique().to_dict()
        if n != {lang: N for lang in SYSTEMS}:
            raise SystemExit(f"no verdict yet: {j} rated {n}")
    res = {"judges": pick, "means": {}, "tests": {}, "also": {}, "agreement": {}, "dollars": total_spent()}
    for j, d in got.items():
        m = d.groupby(["lang", "system"])[["true", "main", "quality"]].mean()
        print(f"\n{j}\n{m.round(3).to_string()}")
        res["means"][j] = {f"{a} {b}": v.to_dict() for (a, b), v in m.iterrows()}
    for name, lang, metric, a, b, sign in TESTS:
        rows = [compare(d, lang, metric, a, b) for d in got.values()]
        res["tests"][name] = {"verdict": verdict(rows, sign), "compare": f"{a} - {b}: {metric}", **dict(zip(got, rows))}
    for lang, metric, a, b in ALSO:
        res["also"][f"{lang} {a} - {b}: {metric}"] = {j: compare(d, lang, metric, a, b) for j, d in got.items()}
    x, y = (d.drop_duplicates(["lang", "id", "position"]).set_index(["lang", "id", "position"]).sort_index() for d in got.values())
    for lang in SYSTEMS:
        res["agreement"][f"between the judges, {lang}"] = agree(x.loc[lang], y.loc[lang])
    for name, r in {**res["tests"], **res["also"]}.items():
        print(f"{r.get('verdict', ''):14s} {name}  " + "  ".join(f"{j} {r[j][0]:+.3f} [{r[j][1]:+.3f}, {r[j][2]:+.3f}]" for j in got))
    res["agreement"].update(with_readers(pick))
    print(json.dumps(res["agreement"], indent=1))
    B.p("llm_judge", "results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")


def with_readers(pick):
    """Kappa of each judge with each reader, averaged over the readers. Empty until both sheets are filled in."""
    if not B.p("human_eval", "key.csv").exists():
        return {}
    key, out = pd.read_csv(B.p("human_eval", "key.csv")), {}
    for j, e in pick.items():
        if not raw(j, e, "readers").exists():
            continue
        d = table(j, e, "readers").set_index(["id", "system"])
        each = []
        for r in (1, 2):
            sheet = H.read_ratings(r, B.p("human_eval"))
            k = key[key.reader == r].drop_duplicates(["article_id", "position"]).copy()
            k[["false", "unsure", "quality", "blank"]] = [sheet[f"{x.news_no}.{x.position}"] for x in k.itertuples()]
            k["judge_true"] = [d.loc[(str(x.article_id), x.system), "true"] for x in k.itertuples()]
            k["judge_quality"] = [d.loc[(str(x.article_id), x.system), "quality"] for x in k.itertuples()]
            t, q = k.dropna(subset=["false"]), k.dropna(subset=["quality"])
            if len(t) and len(q):
                each.append((H.kappa(1 - t["false"].astype(float), t.judge_true), H.kappa(q.quality.astype(float), q.judge_quality, True)))
        if len(each) == 2:
            out[f"{j} with our readers"] = {"true": float(np.mean([x[0] for x in each])), "quality": float(np.mean([x[1] for x in each])), "per reader": each}
    return out


def cost():
    """Three characters per Bangla token and four per English token; 75 tokens of answer per text."""
    sets = {"check": tasks("check"), "test": tasks("test"), **({"readers": reader_tasks()} if B.p("human_eval", "key.csv").exists() else {})}
    for name, some in sets.items():
        size = lambda t: sum(len(m["content"]) for m in messages(t)[1:]) / (3 if t["lang"] == "bangla" else 4) + len(RULES) / 4 + 150
        a, b = sum(map(size, some)), sum(75 * len(t["shown"]) for t in some)
        print(f"{name:8s} {len(some):5d} calls  {a / 1e6:.2f}M tokens in  {b / 1e6:.2f}M out  " + "  ".join(f"{j} ${(a * JUDGES[j]['price'][0] + b * JUDGES[j]['price'][1]) / 1e6:.2f}" for j in JUDGES))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["pack", "cost", "check", "run", "readers", "report"])
    ap.add_argument("--limit", type=float, default=8.0, help="stop when this many dollars are spent, all runs together")
    a = ap.parse_args()
    if a.cmd in ("cost", "pack"):
        {"cost": cost, "pack": pack}[a.cmd]()
    elif a.cmd == "check":
        check(a.limit)
    elif a.cmd in ("run", "readers"):
        name, pick = {"run": "test"}.get(a.cmd, a.cmd), chosen()
        todo = tasks("test") if name == "test" else reader_tasks()
        for judge, effort in pick.items():
            rate(judge, effort, todo, name, a.limit)
        print(f"ALL DONE, ${total_spent():.2f} spent")
    else:
        report()
