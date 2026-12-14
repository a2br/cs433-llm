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
                     "axes.titlesize": 8.5, "axes.labelsize": 8, "axes.edgecolor": MUTED, "axes.linewidth": 0.6,
                     "xtick.color": INK, "ytick.color": INK, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False, "pdf.fonttype": 42})

with open(os.path.join(HERE, "scores.csv")) as f:
    S = {r["id"]: r for r in csv.DictReader(f)}


def val(i, k="score"):
    return float(S[i][k])


def sd(i):
    return float(S[i]["sd"]) if S[i]["sd"] else 0.0


def save(fig, name):
    os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)
    fig.savefig(os.path.join(HERE, "figures", name + ".pdf"), bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def pipeline():
    """The final recipe: one box per training stage, its data, its share of the budget and the step that set it."""
    from matplotlib.colors import to_rgba
    from matplotlib.patches import FancyBboxPatch
    stages = [("Pretraining", ["14 layers, 164M parameters", "56% web, 34% math, 10% code", "stops at update 3,000 of 4,666"],
               "59.7%", "lever 1: step 1", ORANGE),
              ("SFT stage 1: problems first", ["TinyGSM: 679K, seen twice", "MetaMath: 152K, in words", "Magicoder, SmolTalk: 84K"],
               "16.7%", "lever 2: steps 2 and 3", BLUE),
              ("SFT stage 2: calculator last", ["GSM8K: 7.1K, calculator calls", "MBPP: 446 short functions", "102 small updates"],
               "0.5%", "lever 2: step 2", BLUE),
              ("RL, fixed by the course", ["GSM8K and MBPP problems", "10M math, 10M code tokens", "420 updates"],
               "1.0%", "setting: every run", MUTED)]
    after = [None, "38.1", "43.1", "48.6"]   # H4, mean of the 2 runs on the shared pretrained model (r12-simplify.md)
    W, G, H, y0 = 1.36, 0.38, 0.98, 0.2
    fig = plt.figure(figsize=(7.1, 1.3))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 7.1)
    ax.set_ylim(0, 1.3)
    ax.axis("off")
    for k, (name, lines, share, tag, c) in enumerate(stages):
        x = k * (W + G)
        ax.add_patch(FancyBboxPatch((x, y0), W, H, boxstyle="round,pad=0,rounding_size=0.05", fc=to_rgba(c, 0.09), ec=c, lw=0.8))
        ax.text(x + 0.07, y0 + H - 0.15, name, fontsize=7.4, weight="bold", color=INK)
        for j, t in enumerate(lines):
            ax.text(x + 0.07, y0 + H - 0.33 - 0.15 * j, t, fontsize=6.8, color=INK)
        ax.text(x + 0.07, y0 + 0.08, f"{share} of the budget", fontsize=6.8, weight="bold", color=c)
        ax.text(x + W / 2, y0 - 0.12, tag, fontsize=6.6, color=MUTED, ha="center")
        a, b = x + W + 0.03, x + W + (G if k < 3 else 0.24) - 0.03
        ax.annotate("", (b, y0 + H / 2), (a, y0 + H / 2), arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=0.8, mutation_scale=7))
        if after[k]:
            ax.text((a + b) / 2 if k < 3 else b + 0.03, y0 + H / 2 + (0.07 if k < 3 else 0), after[k], fontsize=7.4, weight="bold",
                    color=INK, ha="center" if k < 3 else "left", va="bottom" if k < 3 else "center")
    save(fig, "pipeline")


def steps():
    """The recipe step by step: one row per step, a bar from the score before it to the score after, then the subsets."""
    from matplotlib.colors import to_rgba
    SUBS = ["mbpp_easy", "python_math", "arithmetic", "gsm8k_easy"]
    # step 3 is one row: MetaMath reworded (3a) and backward (3b) together; the text gives them apart
    cols = [("baseline", "v0", MUTED, True), ("1. larger model, math, code", "d14", ORANGE, False),
            ("+ RL", "d14-rl", MUTED, False), ("2. Python first, calculator last", "d14-two", BLUE, False),
            ("3. + solutions in words", "d14-mmb", BLUE, False)]
    rows = [(t, val(i), [float(S[i][k]) for k in SUBS], val(i, "budget"), c, total) for t, i, c, total in cols]
    # final model: mean of its three runs, the third rebuilt from scratch (r12-simplify.md)
    rows.append(("final, 3 runs", 47.79, [14.7, 69.5, 64.9, 42.2], 78.0, MUTED, True))
    from matplotlib.transforms import blended_transform_factory
    W = 3.45
    fig = plt.figure(figsize=(W, 1.62))
    ax = fig.add_axes([1.2 / W, 0.0, 0.66 / W, 0.83])
    fig.text(0.01, 0.97, "The SFT adds 28 of the 41 points", fontsize=8.5, va="top")
    ax.set_xlim(0, 58)
    ax.set_ylim(len(rows) - 0.45, -1.15)
    ax.axis("off")
    tr = blended_transform_factory(fig.transFigure, ax.transData)
    heads = ["mbpp", "py.", "arith.", "gsm.", "budget"]
    xs = [x / W for x in (2.45, 2.68, 2.91, 3.12, 3.44)]
    for x, h in zip(xs, heads):
        fig.text(x, 0, h, transform=tr, ha="right", va="center", fontsize=6.8, color=MUTED).set_y(-0.9)
    ax.text(0, -0.9, "score, and what it adds", ha="left", va="center", fontsize=6.8, color=MUTED)
    prev = 0.0
    for y, (t, score, subs, bud, c, total) in enumerate(rows):
        lo = 0.0 if total else prev
        ax.barh(y, score - lo, left=lo, height=0.62, color=to_rgba(c, 0.45 if total else 0.9), lw=0)
        if 0 < y < len(rows) - 1:
            ax.plot([prev, prev], [y - 1 + 0.31, y - 0.31], color=MUTED, lw=0.4, ls=(0, (1.5, 1.5)))
        lab = ax.text(score + 1.5, y, f"{score:.1f}", va="center", fontsize=7, weight="bold", color=INK)
        if not total:
            ax.annotate(f"+{score - prev:.1f}", (1, 0.5), xycoords=lab, xytext=(2.5, 0), textcoords="offset points",
                        va="center", fontsize=6.8, color=MUTED)
        fig.text(1.15 / W, 0, t, transform=tr, ha="right", va="center", fontsize=7, color=INK).set_y(y)
        for x, v in zip(xs, [f"{u:.1f}" for u in subs] + [f"{bud:.0f}"]):
            fig.text(x, 0, v, transform=tr, ha="right", va="center", fontsize=7, color=INK).set_y(y)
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
    fig, ax = plt.subplots(figsize=(3.45, 1.75))
    ys = [6.3, 5.3, 4.3, 2.4, 1.4, 0.4]
    for y, (_, name, calc, py) in zip(ys, rows):
        ax.plot([calc, py], [y, y], color="#c9c9c9", lw=2, zorder=1)
        ax.plot([calc], [y], marker="o", color=ORANGE, ms=6, mec="white", mew=0.7, zorder=2)
        ax.plot([py], [y], marker="s", color=BLUE, ms=5.6, mec="white", mew=0.7, zorder=2)
        ax.text(calc - 3, y, f"{calc:.1f}", ha="right", va="center", fontsize=6.8)
        ax.text(py + 3, y, f"{py:.1f}", ha="left", va="center", fontsize=6.8)
    ax.set_yticks(ys, [r[1] for r in rows], fontsize=7)
    ax.text(-5.5, 7.0, "arithmetic", fontsize=7.4, fontweight="bold", va="bottom")
    ax.text(-5.5, 3.1, "gsm8k_easy", fontsize=7.4, fontweight="bold", va="bottom")
    ax.set_xlim(-7, 110)
    ax.set_ylim(-0.3, 8.2)
    ax.set_xlabel("questions solved (%)")
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    ax.set_title("Same questions, two answer formats", loc="left", pad=15)
    ax.plot([2], [1.06], marker="o", color=ORANGE, ms=5, transform=ax.get_xaxis_transform(), clip_on=False)
    ax.text(5, 1.06, "calculator (official)", transform=ax.get_xaxis_transform(), va="center", fontsize=7)
    ax.plot([52], [1.06], marker="s", color=BLUE, ms=5, transform=ax.get_xaxis_transform(), clip_on=False)
    ax.text(55, 1.06, "Python function", transform=ax.get_xaxis_transform(), va="center", fontsize=7)
    save(fig, "format_gap")


def two_models():
    """The same post-training steps on the baseline's pretrained model and on ours."""
    steps = [("baseline\nSFT", "v0", "d14"), ("+ RL", "v0-rl", "d14-rl"), ("one-stage\nSFT", "v0-sft", "d14-sft"),
             ("two-stage\nSFT", "v0-two", "d14-two"), ("MetaMath", "v0-mm", "d14-mm"), ("backward\nquestions", None, "d14-mmb")]
    fig, ax = plt.subplots(figsize=(3.45, 2.3))
    base = [(x, val(b)) for x, (_, b, _) in enumerate(steps) if b]
    ax.plot(*zip(*base), color="#9a9a9a", marker="o", ms=4.5, lw=1.6, mec="white", mew=0.6)
    ax.plot(range(len(steps)), [val(o) for _, _, o in steps], color=ORANGE, marker="o", ms=4.5, lw=1.6, mec="white", mew=0.6)
    ax.text(4.12, val("v0-mm") - 2.5, "baseline's pretrained\nmodel (35\u201346% of\nthe budget)", fontsize=6.8, color=MUTED, va="top")
    ax.text(3.75, val("d14-mmb") + 0.8, "ours (61\u201378%)", fontsize=6.8, color=ORANGE, ha="right")
    ax.set_xticks(range(len(steps)))
    ax.set_xticklabels([t for t, _, _ in steps], fontsize=7)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("validation score")
    ax.set_ylim(0, 53)
    ax.set_xlim(-0.3, 5.4)
    ax.set_title("Post-training adds more than a larger pretrained model", loc="left")
    save(fig, "two_models")


def reward():
    with open(os.path.join(HERE, "reward.csv")) as f:
        rows = [r for r in csv.DictReader(f) if r["domain"] == "math"]
    fig, ax = plt.subplots(figsize=(3.45, 1.9))
    for run, c, ls, lw in (("30M", BLUE, "-", 1.6), ("G 30M", ORANGE, "-", 1.6), ("10M", BLUE, (0, (1.2, 1)), 2.2), ("G 10M", ORANGE, (0, (1.2, 1)), 2.2)):
        xy = [(int(r["last_step"]), float(r["mean_reward"])) for r in rows if r["run"] == run]
        ax.plot(*zip(*xy), color=c, ls=ls, lw=lw)
    ax.text(1180, 0.6, "step 3b, 30M + 30M", fontsize=7, ha="center")
    ax.text(1480, 0.04, "step 3a, 30M + 30M", fontsize=7, ha="right")
    ax.annotate("both steps,\n10M + 10M (dotted)", (410, 0.69), xytext=(560, 0.8), fontsize=7, va="center",
                arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 0.6})
    ax.set_xlabel("RL update")
    ax.set_ylabel("mean reward, math")
    ax.set_xlim(0, 1520)
    ax.set_ylim(0, 0.9)
    ax.set_title("Longer RL makes the reward collapse", loc="left")
    save(fig, "reward")


for fig in (pipeline, steps, format_gap, two_models, reward):
    fig()
