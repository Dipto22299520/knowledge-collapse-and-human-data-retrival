"""The LLM judges, with made-up answers. Sends nothing."""
import json
import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import llm_judge as J  # noqa: E402


def answer(n, **kw):
    return json.dumps({"ratings": [{"id": chr(65 + k), "unsupported": "", "true": True, "main_news": True, "quality": 4, **kw} for k in range(n)]})


def test_same_text_is_shown_once_and_names_stay_hidden():
    t = J.task("test", "english", 7, "An article.", {"G0": "One.", "mix": "Two.", "last": "One. ", "human": "Three."}, random.Random(1))
    assert len(t["shown"]) == 3 and t["where"]["G0"] == t["where"]["last"] and t["shown"][t["where"]["mix"]] == "Two."
    text = " ".join(m["content"] for m in J.messages(t))
    assert "mix" not in text and "G0" not in text and "C. " in text


def test_parse():
    assert [x["quality"] for x in J.parse("```json\n" + answer(3) + "\n```", 3)] == [4, 4, 4]
    for bad in (answer(2), answer(4), answer(3, quality=6), "no json"):
        with pytest.raises(Exception):
            J.parse(bad, 3)


def test_changed_number():
    r = random.Random(0)
    new = J.other_number("He paid 250 dollars", "He paid 250 dollars for 300", r)
    assert new != "He paid 250 dollars" and len(new) == 19 and "300" not in new
    bn = J.other_number("২০১৩ সালে", "২০১৩ সালে", r)
    assert bn.endswith(" সালে") and bn[:4] != "২০১৩" and all("০" <= c <= "৯" for c in bn[:4])
    assert J.other_number("no number", "", r) is None


def test_verdict_needs_both_judges():
    up, flat, down = (.1, .05, .15), (.1, -.01, .2), (-.1, -.2, -.05)
    assert J.verdict([up, up], 1) == "holds" and J.verdict([up, flat], 1) == "mixed" and J.verdict([flat, down], 1) == "does not hold" and J.verdict([down, down], -1) == "holds"


class Reply:
    def __init__(self, text, code=200):
        self.status_code, self.text, self.body = code, text, text

    def raise_for_status(self):
        pass

    def json(self):
        return {"model": "fake", "choices": [{"message": {"content": self.body}}], "usage": {"cost": .01, "prompt_tokens": 5, "completion_tokens": 5}}


def small(n):
    return [J.task("test", "english", i, "Text.", {"a": "x", "b": "y"}, random.Random(i)) for i in range(n)]


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    import requests
    monkeypatch.setattr(J.B, "p", lambda *x: tmp_path.joinpath(*x))
    monkeypatch.setattr(J.time, "sleep", lambda s: None)
    monkeypatch.setenv("OPENROUTER_API_KEY", "fake")
    sent = []
    def use(replies):
        def post(url, headers, json, timeout):
            sent.append(json)
            return replies(len(sent))
        monkeypatch.setattr(requests, "post", post)
    return use, sent


def test_resume_retry_and_price(sandbox):
    use, sent = sandbox
    use(lambda n: Reply("broken" if n == 1 else answer(2)))
    J.rate("gemini", "minimal", small(5), "test", 8, workers=1)
    assert len(sent) == 6 and abs(J.total_spent() - .06) < 1e-9  # the broken answer was paid for too
    J.rate("gemini", "minimal", small(5), "test", 8, workers=1)
    assert len(sent) == 6  # nothing is asked twice
    d = J.table("gemini", "minimal", "test")
    assert len(d) == 10 and set(d.system) == {"a", "b"} and sent[0]["provider"]["data_collection"] == "deny"


def test_stops_at_the_limit_and_on_a_bad_key(sandbox):
    use, sent = sandbox
    use(lambda n: Reply(answer(2)))
    with pytest.raises(SystemExit):
        J.rate("gemini", "minimal", small(50), "test", .05, workers=1)
    assert len(sent) == 5
    J.rate("gemini", "minimal", small(50), "test", 8, workers=8)  # goes on with a higher limit
    assert len(sent) == 50 and len(J.saved(J.raw("gemini", "minimal", "test"))) == 50
    use(lambda n: Reply("bad key", 401))
    with pytest.raises(SystemExit, match="401"):
        J.rate("haiku", "none", small(50), "test", 8, workers=1)


def test_the_packed_file_replaces_the_data(sandbox, monkeypatch, tmp_path):
    (tmp_path / "llm_judge").mkdir()
    monkeypatch.setattr(J, "BUILD", {"check": lambda: [{**t, "set": "check"} for t in small(2)], "test": lambda: [{**t, "set": "test"} for t in small(3)]})
    before = J.tasks("test")
    J.pack()
    monkeypatch.setattr(J, "BUILD", {})
    assert J.tasks("test") == before and len(J.tasks("check")) == 2 and J.with_readers({"gemini": "low"}) == {}


def test_key_is_read_from_the_env_file(sandbox):
    assert J.read_key() == "fake"
    J.B.p(".env").write_text('OPEN_ROUTER_API_KEY="sk-or-v1-abc123"\n', encoding="utf-8")
    assert J.read_key() == "sk-or-v1-abc123"


def test_the_planned_tests_match_the_plan():
    plan = (ROOT / "llm_judge" / "plan.md").read_text(encoding="utf-8")
    assert all(f"**{t[0][:2]}**" in plan for t in J.TESTS) and len(J.TESTS) == 6
    assert all(J.JUDGES[j]["model"] in plan for j in J.JUDGES) and "1,000 test articles per language" in plan and J.N == 1000
