"""Orchestration. Every step resumes after a crash and skips finished work.

  python src/run.py pilot                 # Step 1: 2K pipeline test + timing
  python src/run.py baselines             # lead-1 and untuned BanglaT5-small on test
  python src/run.py g0 --seed 1           # train + test G0, then Gate 1 check
  python src/run.py chain --seed 1        # G1..G5 and H_B (needs Gate 1 pass)
  python src/run.py prevent --frac 0.1    # 8d, seed 1
  python src/run.py sample                # 8e, optional
  python src/run.py cure                  # 8c
  python src/run.py human_only            # section 7 control: human pairs alone, same steps as a chain round
  python src/run.py swap                  # 8b
  python src/evaluate.py collect          # merge results
"""
from __future__ import annotations

import argparse
import json
import math

import torch

from common import is_done, load_config, load_split, p, read_jsonl, sentences, timed, write_jsonl, load_clean
from evaluate import gen_to_file, score_run
from modeling import load_model
from train import train

cfg = load_config()
CKPT = cfg.get("chain", {}).get("checkpoint", "last")  # plan: ALWAYS last


def model_path(run_dir):
    return str(p(run_dir, CKPT))


def test_and_score(run_name, run_dir, out_file, seed, rnd):
    gen_to_file(model_path(run_dir), "test", out_file, desc=f"test {run_name}", live_metrics=True)
    score_run(run_name, seed, rnd, out_file, model_dir=model_path(run_dir))


# ---------------------------------------------------------------- baselines / gates

def baselines():
    df = load_clean()
    ids = load_split("test")
    out = p("outputs", "baselines", "lead1_test.jsonl")
    if not out.exists():
        rows = []
        for i in ids:
            s = sentences(df.loc[i, "text"])
            rows.append({"id": i, "summary": s[0] if s else ""})
        write_jsonl(out, rows)
    score_run("baseline_lead1", 0, -1, "outputs/baselines/lead1_test.jsonl")
    gen_to_file(None, "test", "outputs/baselines/untuned_test.jsonl", desc="test untuned", live_metrics=True)
    score_run("baseline_untuned", 0, -1, "outputs/baselines/untuned_test.jsonl", model_dir=cfg["model_name"])


def gate1(seed=1):
    def r2(name):
        f = p("results", "system", f"{name}.json")
        return json.loads(f.read_text())["mean_rouge2"] if f.exists() else None
    g0, lead, unt = r2(f"main_s{seed}_G0"), r2("baseline_lead1"), r2("baseline_untuned")
    if None in (g0, lead, unt):
        raise SystemExit("Gate 1 needs G0, lead-1 and untuned results. Run `baselines` and `g0` first.")
    res = {"G0_rouge2": g0, "lead1_rouge2": lead, "untuned_rouge2": unt, "pass": g0 > lead and g0 > unt}
    p("results", "gate1.json").write_text(json.dumps(res, indent=2))
    print("\n==== GATE 1 ====\n" + json.dumps(res, indent=2))
    print("PASS: G0 beats lead-1 and the untuned model." if res["pass"] else
          "FAIL: do not start the loop. Train longer or fix the data (plan section 5).")
    return res["pass"]


def require_gate1():
    f = p("results", "gate1.json")
    if not f.exists() or not json.loads(f.read_text())["pass"]:
        raise SystemExit("Gate 1 has not passed (results/gate1.json). Stop and report (plan rule 3).")


# ---------------------------------------------------------------- pilot

def pilot():
    rd = "runs/pilot/G0_2k"
    with timed("pilot train 2K"):
        train(rd, "A", "human", seed=1, max_examples=2000, val_size=200)
    gen_to_file(model_path(rd), "test", "outputs/pilot/G0_2k_test.jsonl", desc="pilot test", live_metrics=True)
    score_run("pilot_G0_2k", 1, 0, "outputs/pilot/G0_2k_test.jsonl", model_dir=model_path(rd))
    print("\nTimes are in results/timing.csv. Real 20K train / 20K generate times are logged when G0 runs.")


# ---------------------------------------------------------------- chains

def tune():
    """Choose the number of epochs ONCE, for G0, on human validation data (plan section 3), then freeze it
    in config.yaml. Uses the last checkpoint of each run and never looks at the test set."""
    if cfg["training"]["epochs"] is not None:
        print(f"training.epochs already frozen at {cfg['training']['epochs']}"); return
    per_epoch = math.ceil(len(load_split("A")) / cfg["training"]["batch_size"])
    res = {}
    for e in cfg["training"]["tune_epochs"]:
        rd = f"runs/tune/e{e}"
        with timed(f"train {rd}"):
            train(rd, "A", "human", seed=1, steps=per_epoch * e, val_size=10**9, eval_every=per_epoch * e, no_semantic=True)
        res[e] = json.loads(p(rd, "val_history.json").read_text())[-1]["rouge2"]
    best = max(res, key=res.get)
    p("results").mkdir(parents=True, exist_ok=True)
    p("results", "tune.json").write_text(json.dumps({"val_rouge2_by_epochs": res, "chosen": best}, indent=2))
    c = p("config.yaml"); s = c.read_text(encoding="utf-8")
    assert s.count("  epochs: null") == 1
    c.write_text(s.replace("  epochs: null", f"  epochs: {best}"), encoding="utf-8")
    print(json.dumps(res, indent=2), f"\nfrozen: training.epochs = {best}")


def pool_for_round(k):
    return "A" if k % 2 == 0 else "B"


def chain(seed, tag="main", human_frac=0.0, decode="beam", rounds=None, with_hb=True):
    """G0 is always the main chain's G0 for this seed. tag != main makes a variant chain."""
    rounds = rounds or cfg["chain"]["rounds"]
    base_runs, base_out = f"runs/seed{seed}", f"outputs/seed{seed}"
    runs = base_runs if tag == "main" else f"runs/{tag}/seed{seed}"
    outs = base_out if tag == "main" else f"outputs/{tag}/seed{seed}"
    g0 = f"{base_runs}/G0"
    if not is_done(p(g0)):
        raise SystemExit(f"{g0} not finished. Run `g0 --seed {seed}` first.")
    prev_model = g0
    for k in range(1, rounds + 1):
        src_pool = pool_for_round(k)
        if k == 1 and decode == "beam":
            syn = f"{base_out}/G0_on_{src_pool}.jsonl"  # G0's summaries are shared by all beam chains
        else:
            syn = f"{outs}/G{k-1}_on_{src_pool}.jsonl"
        gen_to_file(model_path(prev_model), src_pool, syn, decode=decode, desc=f"{tag} s{seed} G{k-1} on {src_pool}")
        rd = f"{runs}/G{k}"
        with timed(f"train {rd}"):
            train(rd, src_pool, syn, seed=seed, human_frac=human_frac)
        test_and_score(f"{tag}_s{seed}_G{k}", rd, f"{outs}/G{k}_test.jsonl", seed, k)
        prev_model = rd
    if with_hb and tag == "main":
        rd = f"{runs}/H_B"
        with timed(f"train {rd}"):
            train(rd, "B", "human", seed=seed)
        test_and_score(f"main_s{seed}_H_B", rd, f"{outs}/H_B_test.jsonl", seed, -2)


def g0(seed):
    rd = f"runs/seed{seed}/G0"
    with timed(f"train {rd}"):
        train(rd, "A", "human", seed=seed)
    test_and_score(f"main_s{seed}_G0", rd, f"outputs/seed{seed}/G0_test.jsonl", seed, 0)
    if seed == 1:
        gate1(1)


# ---------------------------------------------------------------- 8c cure

def cure(ns=None, seeds=None):
    require_gate1()
    ns = ns or cfg["chain"].get("cure_n", [500, 2000, 4000])
    seeds = seeds or cfg["chain"]["seeds"]
    T = cfg["training"]
    for s in seeds:
        g5 = f"runs/seed{s}/G5"
        if not is_done(p(g5)):
            print(f"skip seed {s}: {g5} not finished"); continue
        for n in ns:
            steps = math.ceil(n / T["batch_size"]) * T["epochs"]  # same steps for both starts
            for start, init in [("G5", model_path(g5)), ("orig", None)]:
                rd = f"runs/cure/s{s}_{start}_n{n}"
                with timed(f"train {rd}"):
                    train(rd, "C", "human", seed=s, init=init, max_examples=n, steps=steps, val_size=0)
                name = f"cure_s{s}_{start}_n{n}"
                gen_to_file(model_path(rd), "test", f"outputs/cure/{name}_test.jsonl", desc=f"test {name}")
                score_run(name, s, n, f"outputs/cure/{name}_test.jsonl", model_dir=model_path(rd))


def human_only(ns=(8000, 4000), seeds=None):
    """Control for `prevent`: original model on n human pairs (pool C).
    n=8000 also gets the cure() step count; every n gets the steps of one chain round, so training length is equal."""
    require_gate1()
    seeds = seeds or cfg["chain"]["seeds"]
    T = cfg["training"]
    round_steps = math.ceil(len(load_split("A")) / T["batch_size"]) * T["epochs"]
    jobs = [(8000, math.ceil(8000 / T["batch_size"]) * T["epochs"], "")] if 8000 in ns else []
    jobs += [(n, round_steps, f"_steps{round_steps}") for n in ns]
    for n, steps, suffix in jobs:
        for s in seeds:
            tag = f"s{s}_orig_n{n}{suffix}"
            rd, name = f"runs/cure/{tag}", f"cure_{tag}"
            with timed(f"train {rd}"):
                train(rd, "C", "human", seed=s, max_examples=n, steps=steps, val_size=0)
            gen_to_file(model_path(rd), "test", f"outputs/cure/{name}_test.jsonl", desc=f"test {name}")
            score_run(name, s, n, f"outputs/cure/{name}_test.jsonl", model_dir=model_path(rd))


# ---------------------------------------------------------------- 8b swaps

def _part_keys(sd, part):
    if part == "encoder":
        return [k for k in sd if k.startswith("encoder.") and "embed_tokens" not in k]
    if part == "decoder":
        return [k for k in sd if k.startswith("decoder.") and "embed_tokens" not in k]
    if part == "embed":
        return [k for k in sd if k in ("shared.weight", "lm_head.weight") or "embed_tokens" in k]
    raise ValueError(part)


def swap(seeds=None):
    require_gate1()
    seeds = seeds or cfg["chain"]["seeds"]
    for s in seeds:
        g1, g5 = model_path(f"runs/seed{s}/G1"), model_path(f"runs/seed{s}/G5")
        other = s % len(seeds) + 1
        g1o = model_path(f"runs/seed{other}/G1")
        jobs = [(f"swap_s{s}_G5_from_G1", g5, g1)]
        if is_done(p(f"runs/seed{other}/G1")):
            jobs.append((f"swapctl_s{s}_G1_from_G1s{other}", g1, g1o))
        for prefix, tgt_dir, donor_dir in jobs:
            if not (p(tgt_dir).exists() and p(donor_dir).exists()):
                print(f"skip {prefix}: models missing"); continue
            donor = load_model(donor_dir).state_dict()
            for part in ("encoder", "decoder", "embed"):
                name = f"{prefix}_{part}"
                out = f"outputs/swap/{name}_test.jsonl"
                if p("results", "per_article", f"{name}.csv").exists():
                    continue
                m = load_model(tgt_dir)
                sd = m.state_dict()
                for k in _part_keys(sd, part):
                    sd[k].copy_(donor[k])
                m.load_state_dict(sd)
                gen_to_file(None, "test", out, desc=f"test {name}", model=m)
                score_run(name, s, -3, out)
                del m; torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["tune", "pilot", "baselines", "g0", "gate1", "chain", "prevent", "sample", "cure", "human_only", "swap"])
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--frac", type=float, default=0.1)
    ap.add_argument("--force", action="store_true", help="run chain without a Gate 1 pass")
    a = ap.parse_args()
    if a.cmd == "tune": tune()
    elif a.cmd == "pilot": pilot()
    elif a.cmd == "baselines": baselines()
    elif a.cmd == "g0": g0(a.seed)
    elif a.cmd == "gate1": gate1(a.seed)
    elif a.cmd == "chain":
        if not a.force: require_gate1()
        chain(a.seed)
    elif a.cmd == "prevent":
        require_gate1(); chain(a.seed, tag=f"prevent{int(round(a.frac*100))}", human_frac=a.frac)
    elif a.cmd == "sample":
        require_gate1(); chain(a.seed, tag="sample", decode="sample")
    elif a.cmd == "cure": cure()
    elif a.cmd == "human_only": human_only()
    elif a.cmd == "swap": swap()


if __name__ == "__main__":
    main()
