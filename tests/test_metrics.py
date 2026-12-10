"""Metric sanity tests (plan rule 2). Run: python -m pytest tests -q   (or: python tests/test_metrics.py)"""
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np

from common import normalize_text, numbers, sentences, words
from metrics import score_one, system_metrics

GOLDS = [normalize_text(s) for s in [
    "অ্যাপসে মিলবে ঢাকাসহ তিন জেলা আদালতের তথ্য",
    "বিজ্ঞান ও প্রকৌশলে মার্কিন সর্বোচ্চ সম্মাননা পাচ্ছেন বাংলাদেশি গবেষক",
    "বিকল্প শিশুখাদ্য গ্রহণে শিশুর মৃত্যু হলে শাস্তির সুপারিশ",
    "সড়ক দুর্ঘটনায় ১২ জন নিহত",
    "ক্রিকেটে বাংলাদেশের ঐতিহাসিক জয়",
    "পদ্মা সেতুর কাজ শেষ হবে ২০২২ সালে",
]]


def test_gold_vs_gold_is_one():
    for g in GOLDS:
        s = score_one(g, g)
        assert math.isclose(s["rouge1"], 1.0) and math.isclose(s["rouge2"], 1.0) and math.isclose(s["rougeL"], 1.0), (g, s)


def test_gold_vs_shuffled_is_low():
    rng = random.Random(0)
    perm = GOLDS[:]
    while any(a == b for a, b in zip(perm, GOLDS)):
        rng.shuffle(perm)
    r2 = np.mean([score_one(p, g)["rouge2"] for p, g in zip(perm, GOLDS)])
    r1 = np.mean([score_one(p, g)["rouge1"] for p, g in zip(perm, GOLDS)])
    assert r2 < 0.05 and r1 < 0.2, (r1, r2)


def test_rouge_not_zero_on_bangla():
    # Google's default tokenizer strips Bangla and gives ~0. Partial overlap must score > 0.
    s = score_one("ঢাকাসহ তিন জেলা আদালতের তথ্য", GOLDS[0])
    assert 0.3 < s["rouge1"] < 1.0 and s["rouge2"] > 0.2


def test_numbers_bangla_and_english():
    assert numbers("১২ জন, ১,২০০ টাকা, 3.5 শতাংশ") == ["12", "1200", "3.5"]
    s = score_one("সড়ক দুর্ঘটনায় 12 জন নিহত", GOLDS[3], article="দুর্ঘটনায় ১২ জন নিহত হয়েছেন")
    assert s["num_precision"] == 1.0 and s["num_recall"] == 1.0
    s = score_one("সড়ক দুর্ঘটনায় ১৩ জন নিহত", GOLDS[3], article="দুর্ঘটনায় ১২ জন নিহত হয়েছেন")
    assert s["num_precision"] == 0.0 and s["num_recall"] == 0.0


def test_words_keep_vowel_signs():
    assert words("আদালতের তথ্য।") == ["আদালতের", "তথ্য"]


def test_sentences_without_space_after_danda():
    assert sentences("প্রথম বাক্য।দ্বিতীয় বাক্য। তৃতীয়") == ["প্রথম বাক্য।", "দ্বিতীয় বাক্য।", "তৃতীয়"]


def test_empty_prediction():
    s = score_one("", GOLDS[0])
    assert s["rouge2"] == 0.0 and s["empty"] == 1.0 and s["length"] == 0


def test_rare_recall_with_custom_counts():
    counts = {"ঢাকাসহ": 1000, "তিন": 1000, "জেলা": 1000, "আদালতের": 50, "তথ্য": 1000, "অ্যাপসে": 0, "মিলবে": 2}
    s = score_one("অ্যাপসে আদালতের তথ্য", GOLDS[0], counts=counts)
    assert s["recall_rare"] == 0.5          # অ্যাপসে yes, মিলবে no
    assert s["recall_medium"] == 1.0        # আদালতের
    assert math.isclose(s["recall_common"], 0.25)  # only তথ্য of 4


def test_system_metrics():
    m = system_metrics(["এক দুই তিন চার", "এক দুই তিন পাঁচ", "ছয় সাত আট"])
    assert math.isclose(m["shared_first3"], 2 / 3)
    assert m["empty_share"] == 0.0


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
