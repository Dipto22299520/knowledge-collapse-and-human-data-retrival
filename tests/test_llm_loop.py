"""The loop with LLMs, on a tiny random model on the CPU. Downloads nothing."""
import contextlib
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
torch = pytest.importorskip("torch")
import llm_loop as L  # noqa: E402


class Tok:
    """One token per letter."""
    eos_token_id, pad_token_id, bos_token_id = 1, 0, 2

    def __call__(self, s, add_special_tokens=True):
        return type("x", (), {"input_ids": ([2] if add_special_tokens else []) + [3 + ord(c) % 60 for c in s]})

    def batch_decode(self, y, skip_special_tokens=True):
        return ["".join(chr(60 + int(t)) for t in r if t > 2) for r in y]


def llama():
    from transformers import LlamaConfig, LlamaForCausalLM
    return LlamaForCausalLM(LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512))


def qwen():
    """Built like Qwen 3.8 27B: one layer with linear attention, one with full attention."""
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig
    return Qwen3_5ForCausalLM(Qwen3_5TextConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=512,
                                                layer_types=["linear_attention", "full_attention"], linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=8, linear_value_head_dim=8))


@pytest.fixture(params=[llama, qwen])
def lab(monkeypatch, request):
    torch.manual_seed(0)
    m = request.param()
    m.lm_head.weight.data *= 10  # a random output layer can only give tiny scores, and it stays frozen
    for k, v in dict(batch=4, gen=3, new=8, lr=.01, epochs=6).items():
        monkeypatch.setitem(L.C, k, v)
    text = {i: "article " * (1 + i % 3) + str(i) for i in range(10)}
    human = {i: "abcdefgh"[i % 5:] for i in range(10)}
    return L.Lab("llama", {"text": text, "human": human, "full": text, "pools": {"A": list(range(5)), "B": list(range(5, 10)), "test": [0, 7]}}, m, Tok())


def test_lora_starts_as_the_original_model_and_only_it_is_trained(lab):
    n = 14 if "Llama" in type(lab.model).__name__ else 13  # Qwen: 3 + 3 in the linear attention layer, 4 + 3 in the other one
    assert len(lab.parts) == n and sum(p.requires_grad for p in lab.model.parameters()) == 2 * n
    lab.fresh(1)
    first = lab.parts[0].A.clone()
    frozen = lab.parts[0].base.weight.clone()
    a = lab.human_loss([0, 1])
    L.C.update(epochs=60, lr=.003)  # put back by the fixture
    lab.fit(list(range(10)), lab.data["human"], 1, "t")
    assert sum(lab.human_loss([0, 1])) < .7 * sum(a)  # it learns
    assert torch.equal(frozen, lab.parts[0].base.weight) and not torch.equal(first, lab.parts[0].A)
    lab.fresh(1)
    assert torch.equal(first, lab.parts[0].A) and np.allclose(lab.human_loss([0, 1]), a)  # and every round starts again


def test_padding_changes_nothing(lab, monkeypatch):
    monkeypatch.setattr(torch, "autocast", lambda *a, **k: contextlib.nullcontext())  # full precision: rounding must not hide or cause a difference
    lab.fresh(1)
    alone = [lab.human_loss([i])[0] for i in range(6)]
    assert np.allclose(alone, lab.human_loss(list(range(6))), atol=1e-4)
    lab.gen = 1
    one = lab.write(list(range(6)), "t")
    lab.gen = 3
    assert one == lab.write(list(range(6)), "t")


def test_loss_covers_the_summary_and_nothing_else(lab):
    lab.fresh(1)
    src, tgt = [[2, 5, 6, 7]], [[9, 10, 1]]
    loss, n = lab.nll(src, tgt)
    with torch.no_grad():
        z = torch.log_softmax(lab.model(torch.tensor([src[0] + tgt[0]])).logits[0].float(), -1)
    assert n.tolist() == [3] and np.allclose(loss[0].tolist(), [-float(z[3, 9]), -float(z[4, 10]), -float(z[5, 1])], atol=.03)


def test_a_split_batch_gives_the_same_training(lab):
    got = []
    for lab.micro, less_memory in ((4, False), (1, False), (1, True)):
        if less_memory:
            lab.save_memory()
        lab.fresh(1)
        lab.fit(list(range(10)), lab.data["human"], 1, "t")
        got.append(lab.parts[3].B.clone())
    assert torch.allclose(got[0], got[1], atol=2e-2) and torch.allclose(got[1], got[2], atol=2e-2) and got[0].abs().max() > .02


def test_full_memory_makes_the_parts_smaller_and_then_saves_memory(lab, monkeypatch):
    right, said = lab.nll, []

    def nll(src, tgt):
        if len(src) > 1 or not lab.saving:
            raise torch.cuda.OutOfMemoryError
        return right(src, tgt)
    monkeypatch.setattr(lab, "nll", nll)
    lab.fresh(1)
    lab.fit(list(range(4)), lab.data["human"], 1, "t", say=said.append)
    assert lab.micro == 1 and lab.saving and len(said) == 3 and lab.parts[0].B.abs().max() > 0


def test_results_of_another_model_are_not_mixed_in(tmp_path, monkeypatch):
    monkeypatch.setattr(L, "WORK", tmp_path)
    L.out("scores", "qwen_G0_s1_G0.json").write_text('{"family": "qwen", "model": "Qwen/Qwen3-8B-Base", "pool": 10000}')
    with pytest.raises(SystemExit, match="another model"):
        L.run(["qwen"], ["mix"], [1], None)


def test_arms_see_the_same_data(lab, monkeypatch):
    seen = []
    monkeypatch.setattr(lab, "fit", lambda ids, target, seed, label: seen.append({i: target[i] for i in ids}))
    own = {i: "own" for i in range(10)}
    monkeypatch.setitem(L.E.CFG, "frac", .4)
    L.train_round(lab, "mix", 1, own, 1, "x")
    L.train_round(lab, "last", 1, own, 1, "x")
    mix, made, real = seen
    assert mix == {**made, **real} and len(real) == 2 and set(made.values()) == {"own"} and "own" not in real.values()


def test_order_and_verdict():
    j = L.jobs(["mix", "last"])
    assert j[:5] == [("G0", 0), ("mix", 1), ("last", 1), ("mix", 2), ("last", 2)] and len(j) == 11
    assert L.passed((.1, .05, .2), 1) and not L.passed((.1, -.05, .2), 1) and L.passed((-.1, -.2, -.05), -1)
    plan = (ROOT / "llm" / "plan.md").read_text(encoding="utf-8")
    assert all(f"`{n}`" in plan for n, _ in L.FAMILIES.values()) and all(f"**{t[0][:2]}**" in plan for t in L.TESTS)
