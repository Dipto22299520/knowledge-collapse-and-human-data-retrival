"""Tests for the bigger-model loop (src/big.py), on a tiny random Llama on the CPU."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import torch
from transformers import LlamaConfig, LlamaForCausalLM

from big import LoRA, add_lora, batch_loss, left_pad, lora_state, sample, starts_bd

PROMPTS = [[1, 5, 9, 12, 7], [1, 8, 3], [1, 20, 21, 22, 23, 24, 25]]


def tiny():
    torch.manual_seed(0)
    return LlamaForCausalLM(LlamaConfig(vocab_size=60, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128)).eval()


def test_sampling_with_a_repeated_cache_equals_plain_greedy():
    """top_p near 0 makes sampling greedy, so it must match generate() for every prompt length."""
    m = add_lora(tiny())
    got = sample(m, PROMPTS, (0.5, 0.8), 2, pad=0, eos=59, max_new=12, top_p=1e-6)
    for prompt, cands in zip(PROMPTS, got):
        y = m.generate(torch.tensor([prompt]), attention_mask=torch.ones(1, len(prompt)), do_sample=False,
                       max_new_tokens=12, pad_token_id=0, eos_token_id=59)[0, len(prompt):].tolist()
        assert len(cands) == 4 and all(c == [z for z in y if z != 59] for c in cands)


def test_loss_counts_summary_tokens_only():
    m, tgt = add_lora(tiny()), [[4, 59], [6, 7, 59], [9, 59]]
    want, n = 0.0, 0
    for s, t in zip(PROMPTS, tgt):  # one by one, no padding
        lp = m.lm_head.head(m.model(torch.tensor([s + t]))[0])[0].log_softmax(-1)
        want -= sum(lp[len(s) - 1 + j, z].item() for j, z in enumerate(t)); n += len(t)
    assert abs(batch_loss(m, PROMPTS, tgt).item() - want / n) < 1e-4


def test_only_lora_trains_and_a_fresh_adapter_changes_nothing():
    plain = tiny()
    x, a = left_pad([PROMPTS[0]], 0, "cpu")
    before = plain(x, attention_mask=a).logits[:, -1]
    m = add_lora(plain)
    assert torch.allclose(m(x, attention_mask=a).logits[:, -1], before, atol=1e-5)
    batch_loss(m, PROMPTS, [[4, 59]] * 3).backward()
    names = {n for n, q in m.named_parameters() if q.grad is not None}
    assert names == set(lora_state(m)) and all(n.endswith((".A", ".B")) for n in names) and len(names) == 2 * 7 * 2
    assert isinstance(m.model.layers[0].mlp.up_proj, LoRA)


def test_starts_bd():
    assert starts_bd(["বাংলাদেশের খবর", "আজ বাংলাদেশে", "", "বাংলাদেশ জিতেছে"]) == 0.5
