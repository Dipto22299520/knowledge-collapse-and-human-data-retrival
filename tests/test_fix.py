"""Tests for the fix experiment (src/fix.py). Run: python -m pytest tests -q"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np
import torch

from common import ngrams, words
from fix import agreement, choose, copy_share
from metrics import score_one
from train import human_picks, protected_loss


def test_human_picks_match_the_earlier_prevention_runs():
    old = np.random.RandomState(2007).choice(3250, int(round(0.1 * 3250)), replace=False).tolist()
    assert human_picks(3250, 0.1, 2007) == old and len(set(old)) == 325
    assert human_picks(3250, 0.0, 2007) == []


def test_copy_share_equals_the_reported_metric():
    art = "ঢাকায় আজ সকালে ভারী বৃষ্টি হয়েছে এবং রাস্তায় পানি জমেছে"
    for s in ["ঢাকায় আজ সকালে বৃষ্টি হয়েছে এবং রাস্তায় পানি", "আজ সকালে ভারী বৃষ্টি", "অন্য কিছু একটা লেখা"]:
        assert copy_share(s, set(ngrams(words(art), 3))) == score_one(s, s, art)["copy3"]


def test_ruler_follows_the_human_distribution():
    rs = np.random.RandomState(0)
    copies, human, yes = rs.rand(2000, 8), rs.beta(1, 6, 300), np.ones((2000, 8), bool)
    pick = choose(copies, rs.randn(2000, 8), yes, human, slack=0.0)
    got = copies[np.arange(2000), pick]
    assert copies.mean() > 0.45 and abs(got.mean() - human.mean()) < 0.06


def test_choose_rules():
    copies = np.array([[0.20, 0.25, np.nan, 0.90]])
    score, human, yes = np.array([[0.1, 0.5, 0.8, 0.9]]), np.array([0.2, 0.2]), np.ones((1, 4), bool)
    assert choose(copies, score, yes, human)[0] == 1  # two are near the target: the better score wins
    assert choose(copies, score, yes, None)[0] == 3  # no ruler: best score overall
    assert choose(copies, score, np.array([[True, False, True, True]]), human)[0] == 0  # disallowed is skipped
    assert choose(copies, score, np.zeros((1, 4), bool), human)[0] == 1  # nothing allowed: ignore the filter


def test_agreement_prefers_the_typical_candidate():
    a = agreement(["ঢাকায় ভারী বৃষ্টি হয়েছে", "ঢাকায় ভারী বৃষ্টি", "ক্রিকেট ম্যাচ বাতিল", ""])
    assert max(a[:2]) > a[2] == a[3] == 0


def _grads(is_human):
    from transformers import T5Config, T5ForConditionalGeneration
    torch.manual_seed(0)
    m = T5ForConditionalGeneration(T5Config(vocab_size=50, d_model=16, d_kv=8, d_ff=32, num_layers=2, num_heads=2,
                                            dropout_rate=0.0, decoder_start_token_id=0))
    x = torch.randint(2, 50, (4, 7)); a = torch.ones_like(x); y = torch.randint(2, 50, (4, 5))
    loss = protected_loss(m, x, a, y, torch.tensor(is_human)); loss.backward()
    enc = [q.grad for n, q in m.named_parameters() if n.startswith("encoder.block")]
    dec = [q.grad for n, q in m.named_parameters() if n.startswith("decoder.block")]
    return m, x, a, y, loss, enc, dec


def test_synthetic_examples_never_reach_the_encoder():
    *_, enc, dec = _grads([False] * 4)
    assert all(g is None or g.abs().sum() == 0 for g in enc)
    assert all(g is not None for g in dec) and sum(g.abs().sum() for g in dec) > 0


def test_all_human_equals_normal_training():
    m, x, a, y, loss, enc, _ = _grads([True] * 4)
    m.zero_grad(); ref = m(input_ids=x, attention_mask=a, labels=y).loss; ref.backward()
    assert torch.allclose(loss, ref)
    now = [q.grad for n, q in m.named_parameters() if n.startswith("encoder.block")]
    assert all(torch.allclose(g, h, atol=1e-6) for g, h in zip(enc, now))


def test_mixed_batch_uses_only_the_human_rows():
    m, x, a, y, _, enc, _ = _grads([True, False, False, False])
    m.zero_grad()
    m(input_ids=x[:1], attention_mask=a[:1], labels=y[:1]).loss.backward()  # human row alone, 1/4 of the tokens
    now = [q.grad / 4 for n, q in m.named_parameters() if n.startswith("encoder.block")]
    assert all(torch.allclose(g, h, atol=1e-5) for g, h in zip(enc, now))


def test_verdicts_follow_the_plan():
    from fix_report import verdicts
    good = [(1, -.20, -.22, -.18), (2, -.21, -.23, -.19), (3, -.19, -.21, -.17)]
    spread = [(1, -.30, -.32, -.28), (2, -.05, -.07, -.03), (3, -.10, -.12, -.08)]
    r2_ok = [(1, .002, -.003, .007), (2, -.001, -.006, .004), (3, .004, -.001, .009)]
    r2_bad = [(1, .02, .01, .03), (2, -.01, -.015, -.005), (3, .01, .005, .015)]  # seed 2 is clearly worse
    assert verdicts(good, r2_ok) == (True, True)
    assert verdicts(spread, r2_bad) == (False, False)


def test_compare_reads_paired_articles(tmp_path, monkeypatch):
    import pandas as pd
    import fix_report
    d = tmp_path / "results" / "per_article"; d.mkdir(parents=True)
    for run, v in (("fix_ruler_s1_G5", 0.2), ("fix_mix_s1_G5", 0.6)):
        pd.DataFrame({"article_id": range(50), "metric": "copy3", "value": v}).to_csv(d / f"{run}.csv", index=False)
    monkeypatch.setattr(fix_report, "p", lambda *a: tmp_path.joinpath(*a))
    (s, diff, lo, hi), = fix_report.compare("ruler", "mix", "copy3")
    assert s == 1 and abs(diff + 0.4) < 1e-9 and lo <= diff + 1e-9 and hi >= diff - 1e-9


def test_top_opening_counts_the_first_word():
    from fix import top_opening
    w, share = top_opening(["দেশের খবর", "দেশের মাঠে জয়", "নতুন দিন", ""])
    assert w == "দেশের" and share == 0.5
