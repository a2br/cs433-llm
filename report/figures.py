"""Figures of the report, from report/scores.csv and report/reward.csv.

    uv run --no-project --with matplotlib python report/figures.py
"""
import csv
import os

import matplotlib
matplotlib.use("pdf")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#1c1c1c", "#6b6b6b", "#e4e4e4"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Nimbus Roman", "DejaVu Serif"], "font.size": 8,
                     "axes.titlesize": 9, "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.edgecolor": MUTED, "axes.linewidth": 0.6,
                     "xtick.color": INK, "ytick.color": INK, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False, "pdf.fonttype": 42})

with open(os.path.join(HERE, "scores.csv")) as f:
    S = {r["id"]: r for r in csv.DictReader(f)}


def val(i, k="score"):
    return float(S[i][k])


def sd(i):
    return float(S[i]["sd"]) if S[i]["sd"] else 0.0


def half_up(x, nd=1):
    """Round half up, like the text (Python's format rounds half to even)."""
    from decimal import Decimal, ROUND_HALF_UP
    return str(Decimal(str(x)).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def save(fig, name):
    os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)
    fig.savefig(os.path.join(HERE, "figures", name + ".pdf"), bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def pipeline():
    """The final recipe: one box per training stage, its data, its share of the budget and the step that set it."""
    from matplotlib.colors import to_rgba
    from matplotlib.patches import FancyBboxPatch
    stages = [("Pretraining", ["14 layers, width 896", "web 56, math 34, code 10%", "stops at update 3,000 of 4,666"],
               "59.7%", "lever 1: step 1", ORANGE),
              ("SFT stage 1: problems first", ["TinyGSM: 679K, seen twice", "MetaMath: 152K, in words", "Magicoder, SmolTalk: 83K"],
               "16.7%", "lever 2: steps 2 and 3", BLUE),
              ("SFT stage 2: calculator last", ["GSM8K: 7.1K, calculator calls", "TinyGSM 34K, MBPP 446", "102 small updates"],
               "0.5%", "lever 2: step 2", BLUE),
              ("RL, fixed by the course", ["GSM8K, TinyGSM, MBPP", "10M math, 10M code tokens", "about 420 updates"],
               "1.0%", "setting: every run", MUTED)]
    after = [None, "38.1", "43.1", "48.6"]   # H4, mean of the 2 runs on the shared pretrained model (r12-simplify.md)
    W, G, H, y0 = 1.49, 0.3, 1.1, 0.22
    fig = plt.figure(figsize=(7.16, 1.44))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 7.16)
    ax.set_ylim(0, 1.44)
    ax.axis("off")
    for k, (name, lines, share, tag, c) in enumerate(stages):
        x = k * (W + G)
        ax.add_patch(FancyBboxPatch((x, y0), W, H, boxstyle="round,pad=0,rounding_size=0.05", fc=to_rgba(c, 0.09), ec=c, lw=0.8))
        ax.text(x + 0.07, y0 + H - 0.17, name, fontsize=8, weight="bold", color=INK)
        for j, t in enumerate(lines):
            ax.text(x + 0.07, y0 + H - 0.37 - 0.165 * j, t, fontsize=8, color=INK)
        ax.text(x + 0.07, y0 + 0.08, f"{share} of the budget", fontsize=8, weight="bold", color=c)
        ax.text(x + W / 2, y0 - 0.14, tag, fontsize=8, color=MUTED, ha="center")
        a, b = x + W + 0.03, x + W + G - 0.03
        ax.annotate("", (b, y0 + H / 2), (a, y0 + H / 2), arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=0.8, mutation_scale=7))
        if after[k]:
            ax.text((a + b) / 2, y0 + H / 2 + 0.07, after[k], fontsize=8, weight="bold", color=INK, ha="center", va="bottom")
    save(fig, "pipeline")


def steps():
    """The recipe step by step: one row per step, a bar from the score before it to the score after, then the subsets."""
    from matplotlib.colors import to_rgba
    SUBS = ["mbpp_easy", "python_math", "arithmetic", "gsm8k_easy"]
    # step 3 is one row: MetaMath reworded (3a) and backward (3b) together; the text gives them apart
    cols = [("baseline", "v0", MUTED, True), ("1. our pretrained model", "d14", ORANGE, False),
            ("+ RL", "d14-rl", MUTED, False), ("2. Python first, calculator last", "d14-two", BLUE, False),
            ("3. + solutions in words", "d14-mmb", BLUE, False)]
    rows = [(t, val(i), [float(S[i][k]) for k in SUBS], val(i, "budget"), c, total) for t, i, c, total in cols]
    # final recipe: mean of its three runs, the third rebuilt from scratch (STATUS.md, "Hand-in" 3)
    rows.append(("final, 3 runs", 47.79, [14.65, 69.5, 64.83, 42.18], 78.0, MUTED, True))
    from matplotlib.transforms import blended_transform_factory
    W = 3.5
    fig = plt.figure(figsize=(W, 1.78))
    ax = fig.add_axes([1.12 / W, 0.0, 0.55 / W, 0.84])
    fig.text(0.01, 0.98, "The SFT adds 28 of the 40.6 points gained", fontsize=9, va="top")
    ax.set_xlim(0, 58)
    ax.set_ylim(len(rows) - 0.45, -1.15)
    ax.axis("off")
    tr = blended_transform_factory(fig.transFigure, ax.transData)
    heads = ["mbpp", "py.", "arith.", "gsm.", "cost"]
    xs = [x / W for x in (2.4, 2.66, 2.93, 3.21, 3.48)]
    for x, h in zip(xs, heads):
        fig.text(x, 0, h, transform=tr, ha="right", va="center", fontsize=8, color=MUTED).set_y(-0.9)
    ax.text(0, -0.9, "score, and gain", ha="left", va="center", fontsize=8, color=MUTED)
    prev = 0.0
    for y, (t, score, subs, bud, c, total) in enumerate(rows):
        lo = 0.0 if total else prev
        ax.barh(y, score - lo, left=lo, height=0.62, color=to_rgba(c, 0.45 if total else 0.9), lw=0)
        if 0 < y < len(rows) - 1:
            ax.plot([prev, prev], [y - 1 + 0.31, y - 0.31], color=MUTED, lw=0.4, ls=(0, (1.5, 1.5)))
        lab = ax.text(score + 1.5, y, half_up(score), va="center", fontsize=8, weight="bold", color=INK)
        if not total:
            ax.annotate("+" + half_up(score - prev), (1, 0.5), xycoords=lab, xytext=(2, 0), textcoords="offset points",
                        va="center", fontsize=8, color=MUTED)
        fig.text(1.08 / W, 0, t, transform=tr, ha="right", va="center", fontsize=8, color=INK).set_y(y)
        for x, v in zip(xs, [half_up(u) for u in subs] + [half_up(bud, 0)]):
            fig.text(x, 0, v, transform=tr, ha="right", va="center", fontsize=8, color=INK).set_y(y)
        prev = score
    fig.add_artist(plt.Line2D([0.02, 1], [-0.58, -0.58], transform=tr, color=GRID, lw=0.6))
    save(fig, "steps")


def format_gap():
    # scripts/probe.py on data/val (greedy): (calculator, Python), % of the same questions solved.
    # One-stage SFT: d14-333-s3000-x1400m2 (job 5211530), RL 10M + 10M d14-333-s3000-x1400m2-r1 (job 5228319, official 33.97).
    # Final model: H4, mean of d14-333-s3000(-r2)-pyfirstmmb-st2-r1 (jobs 5250021, 5263076).
    rows = [("arithmetic", "one-stage SFT", 8.0, 85.5), ("arithmetic", "one-stage SFT + RL", 30.0, 89.5),
            ("arithmetic", "final model", 69.75, 96.0), ("gsm8k_easy", "one-stage SFT", 17.0, 64.0),
            ("gsm8k_easy", "one-stage SFT + RL", 27.9, 61.9), ("gsm8k_easy", "final model", 42.5, 59.2)]
    fig, ax = plt.subplots(figsize=(3.45, 1.95))
    ys = [6.3, 5.3, 4.3, 2.4, 1.4, 0.4]
    for y, (_, name, calc, py) in zip(ys, rows):
        ax.plot([calc, py], [y, y], color="#c9c9c9", lw=2, zorder=1)
        ax.plot([calc], [y], marker="o", color=INK, ms=6, mec="white", mew=0.7, zorder=2)
        ax.plot([py], [y], marker="s", color=BLUE, ms=5.6, mec="white", mew=0.7, zorder=2)
        ax.text(calc - 3, y, half_up(calc), ha="right", va="center", fontsize=8)
        ax.text(py + 3, y, half_up(py), ha="left", va="center", fontsize=8)
    ax.set_yticks(ys, [r[1] for r in rows], fontsize=8)
    ax.text(-5.5, 7.0, "arithmetic", fontsize=8, fontweight="bold", va="bottom")
    ax.text(-5.5, 3.1, "gsm8k_easy", fontsize=8, fontweight="bold", va="bottom")
    ax.set_xlim(-9, 112)
    ax.set_ylim(-0.3, 8.2)
    ax.set_xlabel("questions solved (%)")
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    ax.set_title("Same questions, two answer formats", loc="left", pad=15)
    ax.plot([2], [1.06], marker="o", color=INK, ms=5, transform=ax.get_xaxis_transform(), clip_on=False)
    ax.text(5, 1.06, "calculator format", transform=ax.get_xaxis_transform(), va="center", fontsize=8)
    ax.plot([58], [1.06], marker="s", color=BLUE, ms=5, transform=ax.get_xaxis_transform(), clip_on=False)
    ax.text(61, 1.06, "Python function", transform=ax.get_xaxis_transform(), va="center", fontsize=8)
    save(fig, "format_gap")


def two_models():
    """The same post-training steps on the baseline's pretrained model and on ours."""
    steps = [("baseline\nSFT", "v0-ref", "d14"), ("+ RL", "v0-rl", "d14-rl"), ("one-stage\nSFT", "v0-sft", "d14-sft"),
             ("step 2", "v0-two", "d14-two"), ("step 3a", "v0-mm", "d14-mm"), ("step 3b", None, "d14-mmb")]
    fig, ax = plt.subplots(figsize=(3.5, 2.1))
    base = [(x, val(b)) for x, (_, b, _) in enumerate(steps) if b]
    ax.plot(*zip(*base), color="#9a9a9a", marker="o", ms=4.5, lw=1.6, mec="white", mew=0.6)
    ax.plot(range(len(steps)), [val(o) for _, _, o in steps], color=ORANGE, marker="o", ms=4.5, lw=1.6, mec="white", mew=0.6)
    ax.text(2.25, 24, "baseline\u2019s pretrained model\n(35\u201346% of the budget)", fontsize=8, color=MUTED, va="top")
    ax.text(3.75, val("d14-mmb") + 0.8, "ours (61\u201378% of the budget)", fontsize=8, color=ORANGE, ha="right")
    ax.set_xticks(range(len(steps)))
    ax.set_xticklabels([t for t, _, _ in steps], fontsize=8)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("validation score")
    ax.set_ylim(0, 53)
    ax.set_xlim(-0.35, 5.35)
    ax.set_title("Post-training adds more than a larger pretrained model", loc="left")
    save(fig, "two_models")


def reward():
    with open(os.path.join(HERE, "reward.csv")) as f:
        rows = [r for r in csv.DictReader(f) if r["domain"] == "math"]
    fig, ax = plt.subplots(figsize=(3.45, 2.0))
    # one color per step; solid: 30M + 30M tokens, dashed and on top: 10M + 10M
    for run, c, ls, lw, z in (("30M", BLUE, "-", 1.2, 2), ("G 30M", INK, "-", 1.2, 2), ("10M", BLUE, (0, (3, 1.6)), 0.9, 3),
                              ("G 10M", INK, (0, (3, 1.6)), 0.9, 3)):
        xy = [(int(r["last_step"]), float(r["mean_reward"])) for r in rows if r["run"] == run]
        ax.plot(*zip(*xy), color=c, ls=ls, lw=lw, zorder=z)
    ax.text(1180, 0.6, "step 3b", fontsize=8, ha="center", color=BLUE)
    ax.text(1480, 0.06, "step 3a", fontsize=8, ha="right", color=INK)
    ax.plot([], [], color=MUTED, lw=1.2, label="30M + 30M tokens")
    ax.plot([], [], color=MUTED, lw=0.9, ls=(0, (3, 1.6)), label="10M + 10M")
    ax.legend(loc="upper right", fontsize=8, handlelength=2.2, borderaxespad=0.2)
    ax.set_xlabel("RL update")
    ax.set_ylabel("mean reward, math")
    ax.set_xlim(0, 1520)
    ax.set_ylim(0, 0.9)
    ax.set_title("Longer RL can collapse the reward", loc="left")
    save(fig, "reward")


for fig in (pipeline, steps, format_gap, two_models, reward):
    fig()
