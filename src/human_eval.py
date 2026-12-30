"""Blind human rating of headlines. Rules: human_eval/plan.md

  python src/human_eval.py make             -> human_eval/reader_1.xlsx, reader_2.xlsx (send) and key.csv (never send)
  python src/human_eval.py score            reads the filled files, writes human_eval/results.json
  python src/human_eval.py make --preview   layout check with seed 1 only, written to human_eval/PREVIEW_do_not_send/
"""
from __future__ import annotations

import argparse
import json
import math
import random

import numpy as np
import pandas as pd

from common import load_clean, load_split, p, read_jsonl, words
from metrics import bootstrap_ci

SHARED, OWN, MAX_WORDS, SEED = 20, 30, 250, 20261230
SYSTEMS = ["human", "g0", "mix", "ruler"]
YES, NO, UNSURE = "হ্যাঁ", "না", "বোঝা যায় না"
HEAD = ["নং", "শিরোনাম", "তথ্য সঠিক?", "মান (1–5)", "মন্তব্য (ঐচ্ছিক)"]
WIDTHS = [7, 62, 17, 13, 34]


def headlines(seed):
    r = lambda f: {x["id"]: x["summary"] for x in read_jsonl(p(f))}
    return {"g0": r(f"outputs/fix_base/fix_base_s{seed}_test.jsonl"), "mix": r(f"outputs/fix_mix/seed{seed}/G5_test.jsonl"),
            "ruler": r(f"outputs/fix_ruler/seed{seed}/G5_test.jsonl")}


def assign(ids, seeds, rng):
    """Which article goes to which reader and which training seed. Never looks at the model outputs."""
    pick = rng.sample(ids, SHARED + 2 * OWN)
    seed_of = {i: seeds[k % len(seeds)] for k, i in enumerate(pick)}
    readers = {1: pick[:SHARED] + pick[SHARED:SHARED + OWN], 2: pick[:SHARED] + pick[SHARED + OWN:]}
    for v in readers.values():
        rng.shuffle(v)
    return readers, seed_of


def lines(text, width):
    return max(1, math.ceil(len(text) / width))


def write_book(path, reader, order, df, shown):
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.worksheet.datavalidation import DataValidation
    F = "Nirmala UI"  # Windows' Bangla font; other systems fall back to their own
    wrap, mid = Alignment(wrap_text=True, vertical="top"), Alignment(horizontal="center", vertical="center", wrap_text=True)
    dark, grey, fill = (PatternFill("solid", fgColor=c) for c in ("1F3864", "EDEDED", "FFF9DB"))
    line = Side(style="thin", color="BFBFBF"); box = Border(line, line, line, line)
    wb = Workbook()
    a = wb.active; a.title = "নির্দেশনা"
    a.column_dimensions["A"].width = 30; a.column_dimensions["B"].width = 80
    b = wb.create_sheet("মূল্যায়ন")
    for c, w in zip("ABCDE", WIDTHS):
        b.column_dimensions[c].width = w
    for c, h in enumerate(HEAD, 1):
        x = b.cell(1, c, h); x.font, x.fill, x.alignment = Font(name=F, bold=True, color="FFFFFF"), dark, mid
    b.row_dimensions[1].height = 24; b.freeze_panes = "A2"
    truth = DataValidation(type="list", formula1=f'"{YES},{NO},{UNSURE}"', allow_blank=True, showErrorMessage=True)
    qual = DataValidation(type="list", formula1='"1,2,3,4,5"', allow_blank=True, showErrorMessage=True)
    b.add_data_validation(truth); b.add_data_validation(qual)
    r, total = 2, 0
    for n, i in enumerate(order, 1):
        b.merge_cells(start_row=r, start_column=1, end_row=r, end_column=5)
        text = f"খবর {n}\n{df.loc[i, 'text']}"
        x = b.cell(r, 1, text); x.font, x.fill, x.alignment = Font(name=F, size=11), grey, wrap
        b.row_dimensions[r].height = min(409, 18 * (1 + lines(text, 125)) + 8)
        r += 1
        for k, h in enumerate(shown[i], 1):
            for c, v in enumerate([f"{n}.{k}", h, None, None, None], 1):
                x = b.cell(r, c, v); x.font, x.border = Font(name=F, size=12 if c == 2 else 11), box
                x.alignment = mid if c in (1, 3, 4) else Alignment(wrap_text=True, vertical="center")
                if c > 2:
                    x.fill = fill
            b.cell(r, 1).number_format = "@"
            truth.add(b.cell(r, 3)); qual.add(b.cell(r, 4))
            b.row_dimensions[r].height = 20 * lines(h, 52) + 8
            r += 1; total += 1
    last = r - 1
    info = [("শিরোনাম মূল্যায়ন", ""),
            ("কী করবেন", "“মূল্যায়ন” পাতায় প্রতিটি খবর পড়ুন। তারপর খবরের নিচের প্রতিটি শিরোনামের জন্য শুধু হলুদ ঘরগুলো পূরণ করুন।"),
            ("তথ্য সঠিক?", f"শিরোনামে যা বলা হয়েছে, তার সবই কি এই খবরে আছে?\n• {YES}: সব তথ্য খবরের সঙ্গে মেলে\n• {NO}: অন্তত একটি তথ্য ভুল, উল্টো, বা খবরে নেই\n• {UNSURE}: শিরোনামটি এত অস্পষ্ট যে বিচার করা যায় না"),
            ("মান (1–5)", "সংবাদপত্রের শিরোনাম হিসেবে এটি কত ভালো?\n5 = খুব ভালো: মূল খবরটি স্পষ্টভাবে বলে, ভাষা স্বাভাবিক\n4 = ভালো: ছোটখাটো সমস্যা\n3 = মোটামুটি: গৌণ বিষয় ধরেছে, বা ভাষা একটু অদ্ভুত\n2 = খারাপ: মূল খবর বোঝা কঠিন, বা ভাষায় বড় ভুল\n1 = খুব খারাপ: ব্যবহারের অযোগ্য"),
            ("উদাহরণ", f"খবর: “ঢাকায় বাসের ধাক্কায় দুজন আহত হয়েছেন।”\nশিরোনাম: “ঢাকায় বাসের ধাক্কায় নিহত ২”\nতথ্য সঠিক? → {NO}      মান → 2      মন্তব্য → আহত, নিহত নয়"),
            ("মনে রাখবেন", "• শুধু দেওয়া খবরটি দেখে বিচার করুন। ইন্টারনেটে খুঁজবেন না, নিজের জানা তথ্যও ব্যবহার করবেন না।\n• একই খবরের দুটি শিরোনাম সমান ভালো হলে একই নম্বর দিন।\n• ছোট হরফ বা ফাঁকের ত্রুটি (যেমন “র ্যালি”) উপেক্ষা করুন।\n• অন্য পাঠকের সঙ্গে আলোচনা করবেন না।\n• লেখা বা সারি বদলাবেন না, মুছবেন না।"),
            ("অগ্রগতি", f"=\"সঠিকতা: \"&COUNTA('মূল্যায়ন'!C2:C{last})&\" / {total}      মান: \"&COUNTA('মূল্যায়ন'!D2:D{last})&\" / {total}\""),
            ("সময়", "মোট প্রায় ২–৩ ঘণ্টা। একবারে শেষ না করলেও চলবে; মাঝে মাঝে সেভ করুন।")]
    for k, (h, t) in enumerate(info, 1):
        x, y = a.cell(k, 1, h), a.cell(k, 2, t)
        x.font = Font(name=F, bold=True, size=16 if k == 1 else 12); y.font = Font(name=F, size=12)
        x.alignment = y.alignment = wrap
        a.row_dimensions[k].height = 30 if k == 1 else 21 * sum(lines(z, 78) for z in str(t).split("\n")) + 12
    a.sheet_view.showGridLines = False
    for s in (a, b):
        s.page_setup.orientation, s.page_setup.fitToWidth, s.page_setup.fitToHeight = "landscape", 1, 0
        s.sheet_properties.pageSetUpPr.fitToPage = True
    wb.save(path)
    return total


def make(preview=False):
    folder = p("human_eval", "PREVIEW_do_not_send") if preview else p("human_eval")
    folder.mkdir(parents=True, exist_ok=True)
    if not preview and (folder / "key.csv").exists():
        raise SystemExit("human_eval/key.csv exists: the sheets were already made. Never remake them after sending.")
    df, seeds, rng = load_clean(), [1] if preview else [1, 2, 3], random.Random(SEED)
    out = {s: headlines(s) for s in seeds}
    ids = [i for i in load_split("test") if len(words(df.loc[i, "text"])) <= MAX_WORDS]
    readers, seed_of = assign(ids, seeds, rng)
    shown, key = {}, []
    for i, s in seed_of.items():
        t = {"human": df.loc[i, "summary"], **{k: v[i] for k, v in out[s].items()}}
        shown[i] = sorted(set(t.values()))  # identical headlines are shown once and share the rating
        rng.shuffle(shown[i])
        key += [{"article_id": i, "seed": s, "system": k, "position": shown[i].index(t[k]) + 1} for k in SYSTEMS]
    key = pd.DataFrame(key)
    where = pd.DataFrame([{"reader": r, "article_id": i, "news_no": n} for r, v in readers.items() for n, i in enumerate(v, 1)])
    for r, order in readers.items():
        n = write_book(folder / f"reader_{r}.xlsx", r, order, df, shown)
        print(f"reader {r}: {len(order)} articles, {n} headlines")
    where.merge(key, on="article_id").to_csv(folder / "key.csv", index=False)


def read_ratings(reader, folder):
    from openpyxl import load_workbook
    rows = {}
    for r in load_workbook(folder / f"reader_{reader}.xlsx")["মূল্যায়ন"].iter_rows(min_row=2, max_col=4, values_only=True):
        no, _, t, q = r
        if no is None or str(no).startswith("খবর"):
            continue
        t = (str(t).strip() if t is not None else "")
        rows[str(no)] = ({YES: 0.0, NO: 1.0}.get(t, np.nan), t == UNSURE, float(q) if q not in (None, "") else np.nan, t == "")
    return rows


def kappa(a, b, weighted=False):
    """Cohen's kappa; weighted = quadratic weights for the 1-5 scale."""
    a, b = np.asarray(a), np.asarray(b)
    cats = np.unique(np.concatenate([a, b]))
    w = (cats[:, None] - cats[None]) ** 2 if weighted else (cats[:, None] != cats[None]).astype(float)
    o = np.array([[np.mean((a == x) & (b == y)) for y in cats] for x in cats])
    e = np.outer(o.sum(1), o.sum(0))
    return float(1 - (w * o).sum() / (w * e).sum()) if (w * e).sum() else float("nan")


def score(folder=None):
    folder = folder or p("human_eval")
    key = pd.read_csv(folder / "key.csv")
    got = {r: read_ratings(r, folder) for r in (1, 2)}
    vals = [got[k.reader][f"{k.news_no}.{k.position}"] for k in key.itertuples()]
    key[["false", "unsure", "quality", "blank"]] = pd.DataFrame(vals, index=key.index).astype(float)
    res = {"blank_truth": int(key.blank.sum()), "blank_quality": int(key.quality.isna().sum()), "systems": {}, "paired": {}, "agreement": {}}
    per = key.groupby(["article_id", "system"])[["false", "unsure", "quality"]].mean().unstack("system")  # readers averaged
    for s in SYSTEMS:
        res["systems"][s] = {m: float(per[m][s].mean()) for m in ("false", "unsure", "quality")}
    for a, b in (("mix", "g0"), ("ruler", "mix"), ("ruler", "g0"), ("g0", "human")):
        for m in ("false", "quality"):
            d = (per[m][a] - per[m][b]).dropna().to_numpy()
            _, lo, hi = bootstrap_ci(d)
            res["paired"][f"{a} - {b}: {m}"] = {"n": len(d), "diff": float(d.mean()), "lo": float(lo), "hi": float(hi)}
    u = key.drop_duplicates(["reader", "article_id", "position"])  # a shared headline counts once
    both = u[u.reader == 1].merge(u[u.reader == 2], on=["article_id", "position"])
    for m, wt in (("false", False), ("quality", True)):
        z = both[[f"{m}_x", f"{m}_y"]].dropna()
        res["agreement"][m] = {"n": len(z), "kappa": kappa(z[f"{m}_x"], z[f"{m}_y"], wt), "same": float((z[f"{m}_x"] == z[f"{m}_y"]).mean())}
    (folder / "results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["make", "score"])
    ap.add_argument("--preview", action="store_true")
    a = ap.parse_args()
    make(a.preview) if a.cmd == "make" else score()
