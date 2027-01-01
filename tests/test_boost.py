"""Tests for the human-headline trial (src/boost.py). Run: python -m pytest tests -q"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import torch
from transformers import T5Config, T5ForConditionalGeneration

from boost import HUMAN_STEPS, qualifies, winner
from fix import round_steps
from train import pair_logits, preference_term, seq_logp, weighted_loss


def tiny():
    torch.manual_seed(0)
    m = T5ForConditionalGeneration(T5Config(vocab_size=50, d_model=16, d_kv=8, d_ff=32, num_layers=1, num_heads=2,
                                            decoder_start_token_id=0, dropout_rate=0.0))
    x, a = torch.randint(2, 50, (4, 9)), torch.ones(4, 9, dtype=torch.long)
    y, yn = torch.randint(2, 50, (4, 5)), torch.randint(2, 50, (4, 6))
    y[1, 3:] = -100
    return m, x, a, y, yn


def test_weight_one_is_the_usual_loss_and_weights_shift_it():
    m, x, a, y, _ = tiny()
    out = m(input_ids=x, attention_mask=a, labels=y)
    assert torch.allclose(weighted_loss(out.logits, y, torch.ones(4)), out.loss, atol=1e-6)
    only = weighted_loss(out.logits, y, torch.tensor([0.0, 1.0, 0.0, 0.0]))
    alone = m(input_ids=x[1:2], attention_mask=a[1:2], labels=y[1:2]).loss
    assert torch.allclose(only, alone, atol=1e-5)


def test_preference_step_raises_human_over_model_headline():
    m, x, a, y, yn = tiny()
    gap = lambda: (lambda h, n: seq_logp(h, y) - seq_logp(n, yn))(*pair_logits(m, x, a, y, yn))
    ref = gap().detach()
    keep = torch.tensor([1.0, 1.0, 1.0, 0.0])
    loss = preference_term(gap(), ref, 0.1, keep)
    assert abs(loss.item() - 0.6931) < 1e-3  # log 2 at the start
    opt = torch.optim.SGD(m.parameters(), lr=0.05)
    for _ in range(20):
        opt.zero_grad(); preference_term(gap(), ref, 0.1, keep).backward(); opt.step()
    assert (gap() - ref)[:3].mean() > 0
    assert preference_term(ref, ref, 0.1, torch.zeros(4)).item() == 0  # all pairs identical: no term, no crash


def test_two_stages_use_the_steps_of_one_round():
    assert round_steps() == 1875 and HUMAN_STEPS == -(-2000 // 32) * 3


def test_selection_rule():
    assert qualifies([-1, -2, -1], [0.5, 0.6, -0.1], 9, 12)
    assert not qualifies([-1, 0.1, -1], [1, 1, 1], 9, 12)      # copying not lower in one seed
    assert not qualifies([-1, -1, -1], [0.2, 0.2, 0.2], 9, 12)  # gain too small
    assert not qualifies([-1, -1, -1], [1, 1, 1], 13, 12)       # too many new words
    assert winner({"a": (24.0, 50), "b": (23.9, 40), "c": (23.0, 10)}) == "b"
    assert winner({}) is None
