"""English test on Colab: the loop, the arms and the planned verdicts. No GPU needed."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import english as E  # noqa: E402


def test_same_human_share_and_steps_as_headline_study():
    from train import human_picks
    ids = list(range(100, 20100))
    assert E.human_ids(ids, 2) == {ids[j] for j in human_picks(20000, 0.1, 2007)}
    assert (E.steps_per_round(), E.human_steps()) == (1875, 189)


class FakeLab:
    def __init__(self):
        import pandas as pd
        ids = list(range(20000))
        self.pools = {"A": ids, "B": ids}
        self.df = pd.DataFrame({"summary": [f"human {i}" for i in ids]}, index=ids)
        self.calls = []

    def fresh_model(self):
        return "bart"

    def fit(self, model, ids, target, seed, steps, label):
        self.calls.append((len(ids), sum(target[i].startswith("human") for i in ids), steps, set(ids)))
        return model


@pytest.mark.parametrize("arm, want", [
    ("G0", [(20000, 20000, 1875)]), ("main", [(20000, 0, 1875)]), ("mix", [(20000, 2000, 1875)]),
    ("last", [(18000, 0, 1686), (2000, 2000, 189)]), ("first", [(2000, 2000, 189), (18000, 0, 1686)])])
def test_each_arm_trains_on_the_planned_data(arm, want):
    lab, own = FakeLab(), {i: f"model {i}" for i in range(20000)}
    E.train_round(lab, arm, 1, own, "B", "x")
    assert [c[:3] for c in lab.calls] == want
    if len(lab.calls) == 2:
        assert not lab.calls[0][3] & lab.calls[1][3] and E.human_ids(lab.pools["B"], 1) in (lab.calls[0][3], lab.calls[1][3])


def test_every_round_is_run_once_and_after_the_round_it_needs():
    j = E.jobs(1)
    assert len(j) == len(set(j)) == 17 and j[0] == ("G0", 0)
    for arm, k in j:
        assert k <= 1 or j.index((arm, k - 1)) < j.index((arm, k))
    assert [E.pool_for(k) for k in range(6)] == list("ABABAB")


def test_the_check_on_a_human_summary():
    a = "Mayor Sadiq Khan said 1,200 homes near York would be built by 2030."
    assert E.names("Khan's plan for Newry-based firms. The BBC said so, Sir") == {"newry", "bbc", "sir"}  # first words do not count
    assert E.supported("Plans for 1,200 homes near York have been backed by Khan.", a)
    assert E.supported("London is not checked when it opens a sentence.", a)
    assert not E.supported("Plans for 1,300 homes near York have been backed.", a)
    assert not E.supported("Plans for homes near Leeds have been backed.", a)


def test_checked_and_half_change_only_the_human_part(monkeypatch):
    monkeypatch.setattr(FakeLab, "checked", lambda self, ids: [i for i in ids if i % 2], raising=False)
    own, lab = {i: f"model {i}" for i in range(20000)}, FakeLab()
    for arm in ("last", "checked", "half"):
        E.train_round(lab, arm, 1, own, "B", "x")
    last, checked, half = lab.calls[:2], lab.calls[2:4], lab.calls[4:]
    assert last[0] == checked[0] == half[0]
    good = {i for i in last[1][3] if i % 2}
    assert checked[1] == (len(good), len(good), 189, good)
    assert half[1][:3] == checked[1][:3] and half[1][3] <= last[1][3] and half[1][3] != good


def test_full_is_2000_checked_summaries_that_include_those_of_checked(monkeypatch):
    monkeypatch.setattr(FakeLab, "checked", lambda self, ids: [i for i in ids if i % 2], raising=False)
    own, lab = {i: f"model {i}" for i in range(20000)}, FakeLab()
    for arm in ("checked", "full"):
        E.train_round(lab, arm, 1, own, "B", "x")
    small, made, human = lab.calls[1][3], lab.calls[2], lab.calls[3]
    assert made[:3] == (18000, 0, 1686) and human[:3] == (2000, 2000, 189)
    assert all(i % 2 for i in human[3]) and small < human[3] and not made[3] & human[3]


def test_later_studies_run_their_own_models(monkeypatch):
    monkeypatch.setattr(E, "STUDY", "checked")
    assert E.jobs(1) == [*(("checked", k) for k in range(1, 6)), ("half", 1)]
    monkeypatch.setattr(E, "STUDY", "full")
    assert E.jobs(1) == [("full", k) for k in range(1, 6)]


def test_scores():
    pytest.importorskip("rouge_score")
    a = "The council has approved plans for 1,200 new homes near the river, it said."
    assert E.words("The council’s £1.5m Plan") == ["the", "council's", "1", "5m", "plan"]
    t3 = E.ngrams(E.words("the council has approved a plan"), 3)
    assert np.mean([g in set(E.ngrams(E.words(a), 3)) for g in t3]) == 0.5
    assert E.numbers("1,200 homes and 3.5 miles") == ["1200", "3.5"]
    s = E.system_scores(["a man died", "a man won", "", "two men won"])
    assert s["empty"] == 1 and s["top_opening"] == 0.5 and s["distinct2"] == 5 / 6


def test_near_copies():
    held = ["one two three four five six seven eight nine ten eleven twelve"]
    train = [held[0] + " extra words here", "a completely different article about something else that shares nothing at all",
             "one two three four five " + " ".join(f"w{i}" for i in range(40))]
    assert E.near_copies(train, held) == {0}


def rows(*d, half=0.1):
    return [(x, x - half, x + half) for x in d]


def made_up(copy_main=(9, 10, 10), r2_main=(-2, -2.1, -2), copy_mix=(8, 8, 8.5), copy_gap=(-9, -9, -9.5), r2_gap=(0.5, 0.6, 0.7), pooled=(0.6, 0.4, 0.8)):
    return {"main G5 - main G1": {"copy3": rows(*copy_main), "rouge2": rows(*r2_main)}, "mix G5 - mix G1": {"copy3": rows(*copy_mix)},
            "last G5 - mix G5": {"copy3": rows(*copy_gap), "rouge2": rows(*r2_gap), "rouge2 pooled": pooled},
            "last G1 - first G1": {"copy3": rows(-5, -5, -5.5)}}


def test_verdicts_follow_the_plan():
    v = E.verdicts(made_up(), {"last": np.float64(1.0)})
    assert all(v.values()) and json.loads(json.dumps(v)) == v
    assert not E.verdicts(made_up(), {"last": 2.5})["human last may be said to stop the copying"]
    v = E.verdicts(made_up(r2_gap=(-0.5, 0.6, 0.7), pooled=(0.3, -0.1, 0.6)), {"last": 0})
    assert not v["H4 human last: ROUGE-2 no worse than mixing"] and not v["H4 human last: ROUGE-2 better than mixing"]
    assert not E.changed(rows(1, 5, 9), 1)  # seeds disagree too much
    assert not E.changed(rows(0.05, 0.06, 0.05), 1)  # intervals touch zero
    assert not E.changed(rows(-1, 5, 5), 1)


def test_notebook_carries_the_current_script():
    nb = json.loads((ROOT / "english_colab.ipynb").read_text(encoding="utf-8"))
    cell = next("".join(c["source"]) for c in nb["cells"] if "".join(c["source"]).startswith("%%writefile"))
    assert cell.split("\n", 1)[1].rstrip() == (ROOT / "src" / "english.py").read_text(encoding="utf-8").rstrip()


def test_a_file_that_is_being_read_does_not_stop_the_run(tmp_path, monkeypatch):
    """Windows refuses to replace an open file. This stopped seeds 1 and 2 once."""
    import threading
    import time
    f = tmp_path / "score.json"
    f.write_text("old")
    held = open(f)
    threading.Timer(0.5, held.close).start()
    E.write(f, "new")
    assert f.read_text() == "new"

    def refuse(*a, **k):
        raise PermissionError
    monkeypatch.setattr(Path, "write_text", refuse)
    E.write_progress(f, "x")

    stop = time.time() + 2
    monkeypatch.undo()
    p = tmp_path / "live.json"

    def read():
        while time.time() < stop:
            try:
                p.read_text()
            except OSError:
                pass
    readers = [threading.Thread(target=read) for _ in range(3)]
    [x.start() for x in readers]
    while time.time() < stop:
        E.write_progress(p, "{}")
    [x.join() for x in readers]
