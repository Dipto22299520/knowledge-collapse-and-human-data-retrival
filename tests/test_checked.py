"""The verdicts of xlsum_en/checked_plan.md. No GPU needed."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import checked as C  # noqa: E402


def rows(*d, half=0.005):
    return [(x, x - half, x + half) for x in d]


def made_up(invent=(-.06, -.062, -.061), copy=(-.2, -.21, -.2), r2_mix=(.01, .01, .01), r2_last=(0, .001, 0), judge=(.05, .05, .051), half=(-.02, -.02, -.021)):
    return {"checked G5 - last G5": {"bad_number": rows(*invent), "rouge2": rows(*r2_last), "judge": rows(*judge)},
            "checked G5 - mix G5": {"copy3": rows(*copy), "rouge2": rows(*r2_mix)},
            "checked G1 - half G1": {"bad_number": rows(*half)}}


def test_everything_holds():
    v = C.verdicts(made_up(), 6.9, 5.9)
    assert all(v.values()) and json.loads(json.dumps(v)) == v


def test_the_check_needs_less_invention_and_the_gain_over_mixing():
    for bad in (made_up(invent=(.01, -.06, -.06)), made_up(copy=(.1, .1, .1)), made_up(r2_mix=(-.01, .03, .03))):
        v = C.verdicts(bad, 5, 5.9)
        assert not v["the check works"] and not v["it undoes the invention"]
    v = C.verdicts(made_up(r2_last=(-.01, -.01, -.01), judge=(0, 0, 0), half=(0, 0, 0)), 7.0, 5.9)
    assert v["the check works"] and not v["it undoes the invention"]
    assert not any(v[k] for k in v if k[:2] in ("C3", "C4", "C5"))


def test_full_size_verdicts():
    def made(r2_last=(.001, 0, .001), invent=(-.09, -.09, -.091), copy=(-.19, -.19, -.2), r2_small=(.005, .006, .005), low=.002, judge=(.08, .08, .081)):
        return {"full G5 - last G5": {"rouge2": rows(*r2_last), "bad_number": rows(*invent), "judge": rows(*judge)},
                "full G5 - mix G5": {"copy3": rows(*copy)}, "full G5 - checked G5": {"rouge2": rows(*r2_small), "rouge2 pooled": (.005, low, .008)}}
    assert all(C.verdicts_full(made()).values())
    for bad in (made(r2_last=(-.01, 0, 0)), made(r2_last=(-.001, 0, 0)), made(invent=(.01, -.09, -.09)), made(copy=(.1, .1, .1))):
        assert not C.verdicts_full(bad)["checking is free at equal size"]
    v = C.verdicts_full(made(r2_small=(-.001, .01, .01)))
    assert v["checking is free at equal size"] and not v["F4 ROUGE-2 better than the small checked set"]
    assert not C.verdicts_full(made(low=-.001))["F4 ROUGE-2 better than the small checked set"]


def test_numbers_written_as_words():
    from side_effects import new_word_number as new
    a = "Two men were held. Police seized 6 cars and 300 phones."
    assert not new("Two men and six cars", a) and not new("One man was held", a) and not new("300 phones", a)
    assert new("Three men were held", a) and new("Dozens of phones were seized", a) and new("seized SIX cars, four vans", a)
    assert not new("Someone often had tension", a)  # only whole words
