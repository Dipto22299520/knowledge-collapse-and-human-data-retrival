"""Tests for the judge check (src/judge.py). Run: python -m pytest tests -q"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np
import torch
from transformers import T5Config, T5ForConditionalGeneration

import judge as J


def tiny(monkeypatch):
    torch.manual_seed(0)
    m = T5ForConditionalGeneration(T5Config(vocab_size=50, d_model=16, d_kv=8, d_ff=32, num_layers=1, num_heads=2,
                                            decoder_start_token_id=0, pad_token_id=0, dropout_rate=0.0))
    monkeypatch.setattr(J, "load_model", lambda path: m.cuda())
    return m, J.Judge("x")


def test_judge_starts_as_the_models_own_preference_and_ignores_padding(monkeypatch):
    m, j = tiny(monkeypatch)
    arts = [[5, 6, 7, 1], [8, 9, 1]]
    cands = [[[10, 11, 1], [12, 1]], [[13, 14, 15, 1], [16, 1]]]
    s, lp = j(*J.batch(arts, cands, [0, 1], 0))
    assert torch.allclose(s, lp)
    one = m(input_ids=torch.tensor([arts[1]]).cuda(), labels=torch.tensor([cands[1][1]]).cuda()).loss
    assert abs(lp[1, 1].item() + one.item()) < 1e-4  # same as the article and candidate alone


def test_training_moves_the_better_candidate_up(monkeypatch):
    _, j = tiny(monkeypatch)
    b = J.batch([[5, 6, 7, 1], [8, 9, 1]], [[[10, 11, 1], [12, 1]], [[13, 14, 15, 1], [16, 1]]], [0, 1], 0)
    target = torch.tensor([[0.0, 0.5], [0.6, 0.1]]).cuda()
    opt = torch.optim.Adam(j.parameters(), lr=1e-2)
    for _ in range(60):
        opt.zero_grad(); J.rank_loss(j(*b)[0], target).backward(); opt.step()
    assert j(*b)[0].argmax(1).tolist() == [1, 0]


def test_picked_and_rule():
    v = np.array([[1, 2, 3], [4, 5, 6]])
    assert J.picked(v, np.array([[0, 9, 1], [9, 0, 0]])).tolist() == [2, 4]
    good = [(1.5, 1.0, 2.0)] * 3
    assert all(J.verdict(good, good, 0.1, 0.5).values())
    assert not J.verdict([(0.8, 0.4, 1.2)] * 3, good, 0.1, 0.5)["beats the normal headline"]
    assert not J.verdict(good, good[:2] + [(0.1, -0.2, 0.4)], 0.1, 0.5)["beats the free choice"]
    assert not J.verdict(good, good, -0.1, 0.5)["meaning not worse"]
    assert not J.verdict(good, good, 0.1, 1.2)["no extra invention"]
