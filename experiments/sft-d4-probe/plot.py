"""Regenerate report figures: python experiments/sft-d4-probe/plot.py."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

HERE = Path(__file__).resolve().parent
PROTOCOLS = {"one_pass": "One pass", "fixed_compute": "Fixed compute (75 steps)"}
RECIPES = {"default": ("Default", "#3869a4", "o"), "new": ("New", "#b45b25", "s")}


def main():
    with (HERE / "scores.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": "white"})

    def draw(ax, protocol, metric):
        for recipe, (label, color, marker) in RECIPES.items():
            data = sorted((r for r in rows if r["protocol"] == protocol and r["recipe"] == recipe), key=lambda r: int(r["step"]))
            ax.plot([int(r["step"]) for r in data], [float(r[metric]) for r in data], marker=marker, color=color, label=label, linewidth=1.8, markersize=5)
        ax.set_ylim(bottom=0)
        ax.set_xlim(20, 125 if protocol == "one_pass" else 80)
        ax.set_xticks([25, 50, 75, 100, 121] if protocol == "one_pass" else [25, 50, 75])
        ax.grid(axis="y", alpha=.22)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.7), sharey=True, layout="constrained")
    for ax, (protocol, title) in zip(axes, PROTOCOLS.items()):
        draw(ax, protocol, "final_score_pct")
        ax.set_title(title)
        ax.set_xlabel("SFT optimizer steps")
    axes[0].set_ylabel("Final score (%)")
    axes[0].legend(frameon=False)
    fig.savefig(HERE / "final_score.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    metrics = {"arithmetic_pct": "Arithmetic", "gsm8k_pct": "GSM8K Easy", "python_math_pct": "Python Math", "mbpp_pct": "MBPP Easy"}
    fig, axes = plt.subplots(4, 2, figsize=(9, 9), layout="constrained", sharex="col", sharey="row")
    for i, (metric, title) in enumerate(metrics.items()):
        for j, (protocol, protocol_title) in enumerate(PROTOCOLS.items()):
            ax = axes[i, j]
            draw(ax, protocol, metric)
            if i == 0:
                ax.set_title(protocol_title)
            if j == 0:
                ax.set_ylabel(title + " (%)")
            if i == 3:
                ax.set_xlabel("SFT optimizer steps")
    axes[0, 0].legend(frameon=False)
    fig.savefig(HERE / "subsets.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
