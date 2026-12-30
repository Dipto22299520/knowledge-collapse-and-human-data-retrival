"""Tests for the rating sheets (src/human_eval.py)."""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import pandas as pd
from openpyxl import load_workbook

import human_eval as H


def test_readers_share_exactly_the_planned_articles():
    r, seed_of = H.assign(list(range(1000)), [1, 2, 3], random.Random(0))
    assert len(r[1]) == len(r[2]) == 50 and len(set(r[1]) & set(r[2])) == 20 and len(seed_of) == 80
    n = pd.Series(seed_of).value_counts()
    assert n.max() - n.min() <= 1


def test_ratings_come_back_to_the_right_system(tmp_path, monkeypatch):
    ids = list(range(100))
    df = pd.DataFrame({"text": [f"খবর লেখা {i}" for i in ids], "summary": [f"মানুষ {i}" for i in ids]}, index=ids)
    monkeypatch.setattr(H, "p", lambda *a: tmp_path.joinpath(*a))
    monkeypatch.setattr(H, "load_clean", lambda: df)
    monkeypatch.setattr(H, "load_split", lambda _: ids)
    monkeypatch.setattr(H, "headlines", lambda s: {"g0": {i: f"শুরু {i}" for i in ids}, "mix": {i: f"মিশ্র {i}" for i in ids},
                                                   "ruler": {i: f"মিশ্র {i}" if i % 2 else f"মাপ {i}" for i in ids}})
    H.make()
    truth = {"মানুষ": (H.YES, 5), "শুরু": (H.YES, 4), "মিশ্র": (H.NO, 2), "মাপ": (H.UNSURE, 3)}
    for r in (1, 2):
        f = tmp_path / "human_eval" / f"reader_{r}.xlsx"
        wb = load_workbook(f); s = wb["মূল্যায়ন"]
        for row in range(2, s.max_row + 1):
            h = s.cell(row, 2).value
            if h:
                s.cell(row, 3).value, s.cell(row, 4).value = truth[h.split()[0]]
        wb.save(f)
    res = H.score()
    S = res["systems"]
    assert res["blank_truth"] == res["blank_quality"] == 0
    assert (S["human"]["quality"], S["g0"]["quality"], S["mix"]["quality"]) == (5, 4, 2)
    assert S["mix"]["false"] == 1 and S["g0"]["false"] == 0 and 2 < S["ruler"]["quality"] < 3 and S["ruler"]["unsure"] > 0
    assert res["agreement"]["quality"]["kappa"] == 1 and res["agreement"]["quality"]["n"] >= 60


def test_kappa():
    assert abs(H.kappa([0, 0, 1, 1], [0, 1, 0, 1])) < 1e-9 and H.kappa([0, 1, 1], [0, 1, 1]) == 1
