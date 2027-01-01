"""Tests for the human-last chain and the length check. Run: python -m pytest tests -q"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np
import pytest

from common import load_split, p
from last import SPLIT, draw_new_articles, reading
from length import cut_share, pool_file, prf, outputs_file, three_conditions


def test_new_articles_are_unused_and_fixed():
    draw_new_articles()
    first = load_split(SPLIT)
    draw_new_articles()
    assert load_split(SPLIT) == first and len(set(first)) == 5000


def test_reading_follows_the_plan():
    assert "keeps more" in reading(True, True, True)
    assert "no measured cost" in reading(True, True, False)
    assert "costs" in reading(True, False, False)
    assert "does not hold" in reading(False, True, True)


def test_three_conditions():
    assert three_conditions([(-2, -3, -1), (-2.1, -3, -1), (-1.9, -3, -1)])
    assert not three_conditions([(-2, -3, 0.1), (-2.1, -3, -1), (-1.9, -3, -1)])
    assert not three_conditions([(-3, -4, -2), (-1, -2, -0.5), (-1.5, -2, -1)])  # seeds too far apart


def test_longer_copy_loses_precision_not_recall():
    gold = "ঢাকায় বাসের ধাক্কায় দুজন আহত"
    a, b = prf((gold, gold)), prf((gold, gold + " হয়েছেন বলে পুলিশ জানায়"))
    assert a[3:6] == [1, 1, 1] and b[4] == 1 and b[3] < 1


def test_cut_share():
    assert cut_share(["ঢাকা"]) == 0 and cut_share(["ঢাকায় বাসের ধাক্কায় দুজন আহত " * 6]) == 1


@pytest.mark.skipif(not p("outputs").exists(), reason="outputs/ is not in git")
def test_files_are_complete():
    assert all(outputs_file(a, s, k).exists() for a in ("mix", "ruler") for s in (1, 2, 3) for k in range(6))
    assert all(pool_file(a, s, k).exists() for a in ("mix", "ruler") for s in (1, 2, 3) for k in range(5))
