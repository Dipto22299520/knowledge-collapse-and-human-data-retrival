"""Figures and numbers for report.md.

  python src/report.py

Reads results/summary.csv (always) and results/per_article.csv (if present: adds
paired bootstrap intervals and the 8a breakdowns by category and article length).
Writes results/plots/*.png, results/report_numbers.json, and, with per-article data,
results/bootstrap.csv, results/breakdown_category.csv, results/breakdown_length.csv.
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import load_config, p

cfg = load_config()
OUT = p("results", "plots")
OUT.mkdir(parents=True, exist_ok=True)

# validated palette (light): slots 1-4. Text stays in ink colors, never series colors.
C = ["#257de0", "#f47230", "#00b894", "#f2a600"]
INK, INK2, GRID, AXIS, REF = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#8a8a8a"
plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans", "sans-serif"], "font.size": 10,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlecolor": INK, "axes.titlesize": 11,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "xtick.color": INK2, "ytick.color": INK2, "legend.frameon": False,
    "legend.labelcolor": INK2, "lines.linewidth": 2, "figure.dpi": 150, "savefig.bbox": "tight",
    "savefig.facecolor": "white",
})

S = pd.read_csv(p("results", "summary.csv")).set_index("run")
SEEDS = cfg["chain"]["seeds"]
R = list(range(cfg["chain"]["rounds"] + 1))
N = {}  # numbers for the report


def v(run, m, scale=100):
    x = S.loc[run, f"mean_{m}" if f"mean_{m}" in S.columns else m]
    return float(x) * (scale if not m.startswith("loss") and m not in ("length", "vocab_size") else 1)


def chain_vals(m, tag="main", seeds=SEEDS):
    return np.array([[v(f"{tag}_s{s}_G{k}", m) for k in R] for s in seeds])


def save(fig, name):
    fig.savefig(OUT / name)
    plt.close(fig)


def label_end(ax, x, y, text, color=INK2, dy=0):
    ax.annotate(text, (x, y), xytext=(6, dy), textcoords="offset points", va="center", color=color, fontsize=9)


# ---------------------------------------------------------------- numbers: loop
def loop_numbers():
    for m in ["rouge2", "recall_rare", "rouge1", "rougeL", "labse", "bertscore", "recall_medium", "recall_common",
              "num_recall", "num_precision", "distinct2", "vocab_size", "shared_first3", "copy3", "length",
              "loss_all", "loss_rare", "loss_medium", "loss_common"]:
        a = chain_vals(m)
        hb = np.array([v(f"main_s{s}_H_B", m) for s in SEEDS])
        drop = a[:, 5] - a[:, 1]  # G5 - G1, per seed
        N[m] = {
            "by_round_mean": a.mean(0).round(3).tolist(), "by_round": a.round(3).tolist(),
            "H_B": hb.round(3).tolist(), "H_B_mean": round(hb.mean(), 3),
            "loop_G5_minus_G1": drop.round(3).tolist(), "loop_mean": round(drop.mean(), 3),
            "loop_range": round(drop.max() - drop.min(), 3), "loop_sd": round(drop.std(ddof=1), 3),
            "one_time_G1_minus_HB": (a[:, 1] - hb).round(3).tolist(), "one_time_mean": round((a[:, 1] - hb).mean(), 3),
            "same_sign_all_seeds": bool((drop < 0).all() or (drop > 0).all()),
            "ratio_to_range": round(abs(drop.mean()) / max(1e-9, drop.max() - drop.min()), 2),
        }


# ---------------------------------------------------------------- gold reference (human summaries)
def gold_reference():
    try:
        from common import load_clean, load_split, words, ngrams
        df = load_clean(); ids = load_split("test")
        cp, ln = [], []
        for i in ids:
            s, t = df.loc[i, "summary"], df.loc[i, "text"]
            w = words(s); a3 = set(ngrams(words(t), 3)); s3 = ngrams(w, 3)
            ln.append(len(w))
            if s3: cp.append(sum(x in a3 for x in s3) / len(s3))
        N["gold_test"] = {"copy3": round(100 * float(np.mean(cp)), 2), "length": round(float(np.mean(ln)), 2)}
    except Exception as e:  # data not on this machine
        N["gold_test"] = {"copy3": None, "length": None, "note": str(e)}


# ---------------------------------------------------------------- fig 1: by round
def fig_by_round():
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, m, title, unit in [(axes[0], "rouge2", "ROUGE-2 F1 on the test set", "ROUGE-2 F1 (%)"),
                               (axes[1], "recall_rare", "Rare-word recall", "recall of rare gold words (%)")]:
        a = chain_vals(m)
        for j, s in enumerate(SEEDS):
            ax.plot(R, a[j], color=C[0], lw=1, alpha=0.35, marker="o", ms=3)
        ax.plot(R, a.mean(0), color=C[0], lw=2.2, marker="o", ms=6)
        hb = np.mean([v(f"main_s{s}_H_B", m) for s in SEEDS])
        ax.axhline(hb, color=REF, lw=1.2, ls="--")
        close = abs(a.mean(0)[-1] - hb) < 0.08 * (ax.get_ylim()[1] - ax.get_ylim()[0])
        label_end(ax, 5, a.mean(0)[-1], "mean of 3 seeds", INK, dy=-7 if close and a.mean(0)[-1] < hb else 0)
        label_end(ax, 5, hb, "H_B (human)", INK2, dy=7)
        ax.set_xticks(R, [f"G{k}" for k in R]); ax.set_xlim(-0.3, 6.4)
        ax.set_title(title); ax.set_ylabel(unit)
    axes[0].text(0, -0.2, "Thin lines: seeds 1–3. Each model trains on the previous model's summaries.",
                 transform=axes[0].transAxes, color=INK2, fontsize=8.5)
    save(fig, "fig1_by_round.png")


# ---------------------------------------------------------------- fig 2: loss split
def fig_loss_split():
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    for ax, m, title, unit, sign in [
            (axes[0], "rouge2", "Loss split, ROUGE-2", "ROUGE-2 points lost", -1),
            (axes[1], "loss_all", "Loss split, NLL of human summaries", "NLL increase (nats/token)", 1)]:
        ot = sign * np.array(N[m]["one_time_G1_minus_HB"]); lp = sign * np.array(N[m]["loop_G5_minus_G1"])
        x = np.arange(2)
        ax.bar(x, [ot.mean(), lp.mean()], width=0.5, color=[C[1], C[0]], zorder=2)
        for k, arr in enumerate([ot, lp]):
            ax.scatter(np.full(3, k) + np.array([-0.08, 0, 0.08]), arr, color=INK, s=14, zorder=3)
            ax.annotate(f"{arr.mean():.2f}", (k, max(arr.max(), arr.mean())), xytext=(0, 6), textcoords="offset points",
                        ha="center", color=INK, fontsize=9.5)
        ax.set_xticks(x, ["one-time loss\n(H_B → G1)", "loop loss\n(G1 → G5)"])
        ax.axhline(0, color=AXIS, lw=1); ax.set_title(title); ax.set_ylabel(unit); ax.grid(axis="x", visible=False)
        ax.set_ylim(min(0, ot.min(), lp.min()) - 0.1, max(ot.max(), lp.max()) * 1.25)
    axes[0].text(0, -0.28, "Bars: mean of 3 seeds. Dots: each seed. Starting gap (human vs H_B) is in the text.",
                 transform=axes[0].transAxes, color=INK2, fontsize=8.5)
    save(fig, "fig2_loss_split.png")


# ---------------------------------------------------------------- fig 3: word groups
def fig_word_groups():
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    for c, g in zip(C, ["rare", "medium", "common"]):
        a = chain_vals(f"recall_{g}").mean(0)
        d = a - a[1]
        ax.plot(R[1:], d[1:], color=c, marker="o", ms=6)
        label_end(ax, 5, d[-1], f"{g} ({a[1]:.1f}% → {a[-1]:.1f}%)", INK)
    ax.axhline(0, color=AXIS, lw=1)
    ax.set_xticks(R[1:], [f"G{k}" for k in R[1:]]); ax.set_xlim(0.8, 7.2)
    ax.set_title("Recall of gold words by frequency group, change from G1")
    ax.set_ylabel("change in recall (points)")
    ax.text(0, -0.17, "Mean of 3 seeds. Groups from word counts in human summaries of pools A+B (rare ≤5, common ≥100).",
            transform=ax.transAxes, color=INK2, fontsize=8.5)
    save(fig, "fig3_word_groups.png")


# ---------------------------------------------------------------- fig 4: cure
def fig_cure():
    ns = cfg["chain"].get("cure_n", [500, 2000, 4000])
    fig, ax = plt.subplots(figsize=(6.8, 4))
    res = {}
    for c, start, lab in [(C[0], "G5", "from G5 (collapsed)"), (C[1], "orig", "from original BanglaT5-small")]:
        a = np.array([[v(f"cure_s{s}_{start}_n{n}", "rouge2") for n in ns] for s in SEEDS])
        res[start] = a
        for j in range(len(SEEDS)):
            ax.scatter(ns, a[j], color=c, s=12, alpha=0.5, zorder=3)
        ax.plot(ns, a.mean(0), color=c, marker="o", ms=6, zorder=4)
        label_end(ax, ns[-1], a.mean(0)[-1], lab, INK)
    g5 = N["rouge2"]["by_round_mean"][5]; g1 = N["rouge2"]["by_round_mean"][1]; hb = N["rouge2"]["H_B_mean"]
    for y, t, dy in [(g5, "G5, no repair", -11), (g1, "G1", 3), (hb, f"H_B ({cfg['data']['pools']['B']:,} human pairs)", 3)]:
        ax.axhline(y, color=REF, ls="--", lw=1)
        ax.annotate(t, (300, y), xytext=(0, dy), textcoords="offset points", color=INK2, fontsize=8.5)
    ax.set_xscale("log"); ax.set_xticks(ns, [f"{n:,}" for n in ns]); ax.minorticks_off(); ax.set_xlim(300, 14000)
    ax.set_xlabel("fresh human pairs from pool C (same steps for both starts)")
    ax.set_ylabel("ROUGE-2 F1 (%)"); ax.set_title("Repair: fine-tune on n human pairs")
    save(fig, "fig4_cure.png")
    N["cure"] = {st: {"by_n_mean": a.mean(0).round(3).tolist(), "by_n": a.round(3).tolist()} for st, a in res.items()}
    N["cure"]["gap_G5_minus_orig"] = (res["G5"].mean(0) - res["orig"].mean(0)).round(3).tolist()
    N["cure"]["share_of_loop_loss_recovered"] = ((res["G5"].mean(0) - g5) / (g1 - g5)).round(3).tolist()
    for st in ("G5", "orig"):
        N["cure"][st]["loss_all_by_n_mean"] = np.array(
            [[v(f"cure_s{s}_{st}_n{n}", "loss_all") for n in ns] for s in SEEDS]).mean(0).round(3).tolist()


# ---------------------------------------------------------------- fig 5: drift
def fig_drift():
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    g = N["gold_test"]
    for ax, m, title, unit, gold in [(axes[0], "copy3", "Summary 3-grams copied from the article", "% of 3-grams", g["copy3"]),
                                     (axes[1], "length", "Summary length", "words", g["length"])]:
        a = chain_vals(m)
        for j in range(len(SEEDS)):
            ax.plot(R, a[j], color=C[0], lw=1, alpha=0.35, marker="o", ms=3)
        ax.plot(R, a.mean(0), color=C[0], marker="o", ms=6)
        label_end(ax, 5, a.mean(0)[-1], "models", INK)
        if gold is not None:
            ax.axhline(gold, color=REF, ls="--", lw=1.2)
            ax.annotate("human summaries", (0, gold), xytext=(0, 4), textcoords="offset points", color=INK2, fontsize=8.5)
        ax.set_xticks(R, [f"G{k}" for k in R]); ax.set_xlim(-0.3, 5.9); ax.set_title(title); ax.set_ylabel(unit)
    save(fig, "fig5_drift.png")


# ---------------------------------------------------------------- fig 6: hidden knowledge
def fig_hidden():
    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    for c, g in zip(C, ["rare", "medium", "common"]):
        a = chain_vals(f"loss_{g}").mean(0)
        ax.plot(R, a, color=c, marker="o", ms=6)
        label_end(ax, 5, a[-1], f"{g} words", INK)
    ax.set_xticks(R, [f"G{k}" for k in R]); ax.set_xlim(-0.3, 6.2)
    ax.set_title("Model loss on human summaries (hidden knowledge)")
    ax.set_ylabel("NLL per word (nats)")
    ax.text(0, -0.17, "Mean of 3 seeds. Lower is better. Per-word loss = sum over the word's sub-word pieces.",
            transform=ax.transAxes, color=INK2, fontsize=8.5)
    save(fig, "fig6_hidden_knowledge.png")


# ---------------------------------------------------------------- fig 7: variants (seed 1)
def fig_variants():
    variants = [("main", "main loop (beam 4)"), ("prevent10", "10% human each round"),
                ("prevent20", "20% human each round"), ("sample", "top-p sampling loop")]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9))
    N["variants_s1"] = {}
    for ax, m, title, unit in [(axes[0], "rouge2", "ROUGE-2 F1, seed 1", "ROUGE-2 F1 (%)"),
                               (axes[1], "loss_all", "NLL of human summaries, seed 1", "nats/token")]:
        ends = []
        for c, (tag, lab) in zip(C, variants):
            y = [v("main_s1_G0", m)] + [v(f"{tag}_s1_G{k}", m) for k in R[1:]]
            ax.plot(R, y, color=c, marker="o", ms=5)
            ends.append((y[-1], lab))
            N["variants_s1"].setdefault(tag, {})[m] = np.round(y, 3).tolist()
        ends.sort()
        ys = [e[0] for e in ends]
        span = (max(ys) - min(ys)) or 1
        gap = 0.07 * (ax.get_ylim()[1] - ax.get_ylim()[0])
        for k in range(1, len(ys)):  # nudge end labels apart
            ys[k] = max(ys[k], ys[k - 1] + gap)
        for (y0, lab), y1 in zip(ends, ys):
            ax.annotate(lab, (5, y0), xytext=(5.15, y1), textcoords="data", va="center", color=INK, fontsize=8.5)
        ax.set_xticks(R, [f"G{k}" for k in R]); ax.set_xlim(-0.3, 7.6); ax.set_title(title); ax.set_ylabel(unit)
    axes[0].text(0, -0.2, "One seed: gives a direction, not a proof. G0 is shared. Test decoding is beam 4 for every chain.",
                 transform=axes[0].transAxes, color=INK2, fontsize=8.5)
    save(fig, "fig7_variants_seed1.png")


# ---------------------------------------------------------------- fig 8: swaps
def fig_swap():
    parts = ["encoder", "decoder", "embed"]
    gain = np.array([[v(f"swap_s{s}_G5_from_G1_{pt}", "rouge2") - v(f"main_s{s}_G5", "rouge2") for pt in parts] for s in SEEDS])
    ctl = np.array([[v(f"swapctl_s{s}_G1_from_G1s{s % 3 + 1}_{pt}", "rouge2") - v(f"main_s{s}_G1", "rouge2") for pt in parts]
                    for s in SEEDS])
    fig, ax = plt.subplots(figsize=(7, 3.8))
    x = np.arange(len(parts)); w = 0.34
    for off, arr, c, lab in [(-w / 2 - 0.01, gain, C[0], "G5 with this part from G1 (same seed)"),
                             (w / 2 + 0.01, ctl, C[1], "control: G1 with this part from another seed's G1")]:
        ax.bar(x + off, arr.mean(0), width=w, color=c, label=lab, zorder=2)
        for k in range(len(parts)):
            ax.scatter(np.full(3, x[k] + off), arr[:, k], color=INK, s=12, zorder=3)
            ax.annotate(f"{arr[:, k].mean():+.2f}", (x[k] + off, max(arr[:, k].max(), 0)), xytext=(0, 5),
                        textcoords="offset points", ha="center", color=INK, fontsize=9)
    loop = -N["rouge2"]["loop_mean"]
    ax.axhline(loop, color=REF, ls="--", lw=1)
    ax.annotate(f"full loop loss ({loop:.2f})", (-0.45, loop), xytext=(0, 4), textcoords="offset points", color=INK2, fontsize=8.5)
    ax.axhline(0, color=AXIS, lw=1)
    ax.set_xticks(x, ["encoder", "decoder", "embeddings +\noutput layer"]); ax.grid(axis="x", visible=False)
    ax.set_ylabel("change in ROUGE-2 (points)"); ax.set_title("Part swaps: where is the damage?")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1, fontsize=8.5)
    ax.set_ylim(min(-0.6, ctl.min() - 0.1), loop + 0.4)
    save(fig, "fig8_swap.png")
    N["swap"] = {"parts": parts, "gain_mean": gain.mean(0).round(3).tolist(), "gain": gain.round(3).tolist(),
                 "control_mean": ctl.mean(0).round(3).tolist(), "control": ctl.round(3).tolist(),
                 "control_max_abs": round(float(np.abs(ctl).max()), 3)}


# ---------------------------------------------------------------- per-article: bootstrap + 8a
def per_article():
    f = p("results", "per_article.csv")
    if not f.exists():
        N["bootstrap"] = "pending: results/per_article.csv not on this machine (run on the server)"
        return
    from metrics import bootstrap_ci
    pa = pd.read_csv(f)
    rows = []
    for m in ["rouge2", "recall_rare", "rouge1", "rougeL", "labse", "bertscore", "num_recall", "loss_all",
              "copy3", "length", "recall_medium", "recall_common"]:
        for s in SEEDS:
            for a_run, b_run, label in [(f"main_s{s}_G1", f"main_s{s}_G5", "loop G5-G1"),
                                        (f"main_s{s}_H_B", f"main_s{s}_G1", "one-time G1-H_B")]:
                a = pa[(pa.run == a_run) & (pa.metric == m)].set_index("article_id").value
                b = pa[(pa.run == b_run) & (pa.metric == m)].set_index("article_id").value
                d = (b - a).dropna().to_numpy()
                if len(d) == 0:
                    continue
                mean, lo, hi = bootstrap_ci(d, seed=s)
                sc = 1 if m.startswith("loss") or m == "length" else 100
                rows.append({"metric": m, "seed": s, "contrast": label, "n": len(d), "mean": mean * sc,
                             "ci_lo": lo * sc, "ci_hi": hi * sc, "excludes_zero": bool(lo > 0 or hi < 0)})
    bt = pd.DataFrame(rows)
    bt.round(4).to_csv(p("results", "bootstrap.csv"), index=False)
    N["bootstrap"] = bt.round(3).to_dict("records")

    # 8a: by category and article length, G1 vs G5, ROUGE-2
    from common import load_clean
    df = load_clean()
    sub = pa[(pa.metric == "rouge2") & pa.run.str.match(r"main_s\d_G[15]$")].copy()
    sub["model"] = sub.run.str[-2:]
    sub["words"] = sub.article_id.map(df.text.str.split().str.len())
    q = sub.drop_duplicates("article_id").words.quantile([1 / 3, 2 / 3]).tolist()
    sub["length_bin"] = pd.cut(sub.words, [-1, q[0], q[1], 1e9], labels=["short", "medium", "long"])
    top = sub.drop_duplicates("article_id").category.value_counts()
    sub["cat"] = sub.category.where(sub.category.isin(top[top >= 50].index), "other")
    for col, name in [("cat", "category"), ("length_bin", "length")]:
        t = sub.pivot_table(index=col, columns="model", values="value", aggfunc="mean", observed=True) * 100
        t["drop_G5_minus_G1"] = t["G5"] - t["G1"]
        t["n_articles"] = sub.drop_duplicates("article_id").groupby(col, observed=True).size()
        t.round(2).to_csv(p("results", f"breakdown_{name}.csv"))
        N[f"breakdown_{name}"] = t.round(2).reset_index().to_dict("records")


def main():
    loop_numbers()
    gold_reference()
    for fig in (fig_by_round, fig_loss_split, fig_word_groups, fig_cure, fig_drift, fig_hidden, fig_variants, fig_swap):
        try:
            fig()
        except KeyError as e:  # that experiment has not been run in this workspace
            plt.close("all"); print(f"skipped {fig.__name__}: no run {e}")
    per_article()
    p("results", "report_numbers.json").write_text(json.dumps(N, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: N[k] for k in ["rouge2", "recall_rare", "copy3", "gold_test", "cure", "swap"] if k in N}, indent=1))


if __name__ == "__main__":
    main()
