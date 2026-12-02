"""Export scores and compute from official evaluation JSON files."""
import argparse
import csv
import json
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SUBSETS = ("math/arithmetic", "math/gsm8k_easy", "code/python_math", "code/mbpp_easy")
METRICS = (*SUBSETS, "final_score")
FLOPS = ("pretrain_flops", "sft_flops", "rl_flops")


def load_result(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    summary, budget = data["summary"], data["budget"]
    row = {"model": data["model"], "source": str(path), "suite": data["suite"]}
    for name in SUBSETS:
        subset = summary["subsets"].get(name)
        row[name] = 100 * subset["accuracy"] if subset is not None else None
        row[f"{name}_n"] = subset["n"] if subset is not None else 0
    row["final_score"] = 100 * summary["final_score"]
    row["num_problems"] = summary["num_problems"]
    for name in (*FLOPS, "total_flops", "data_flops", "budget_flops", "within_budget"):
        row[name] = budget[name]
    row["budget_pct"] = 100 * budget["fraction_of_budget"]
    return row, data["config"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summaries", nargs="+", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--kind", choices=("comparison", "checkpoints"), default="comparison",
                        help="Use checkpoints only for ordered steps of the same training run.")
    args = parser.parse_args()
    loaded = [load_result(path) for path in args.summaries]
    rows = [row for row, _ in loaded]
    signatures = [(row["suite"], tuple(row[f"{s}_n"] for s in SUBSETS), config)
                  for row, config in loaded]
    comparable = all(sig == signatures[0] for sig in signatures[1:])
    complete = all(all(row[f"{s}_n"] > 0 for s in SUBSETS) for row in rows)
    if not comparable or not complete:
        warnings.warn("Different suite/config/subset counts or missing subsets; scores may not be comparable.")
    # Matching counts do not establish that the exact same questions were evaluated.
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "scores.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    labels = [str(r["model"]) for r in rows]
    if len(set(labels)) != len(labels):
        labels = [f"{label} ({i + 1})" for i, label in enumerate(labels)]
    metric_labels = [m.split("/")[-1] for m in METRICS]
    fig, ax = plt.subplots(figsize=(max(9, min(18, 1.4 * len(rows) + 5)), 5))
    if args.kind == "checkpoints" and len(rows) > 1:
        for key, label in zip(METRICS, metric_labels):
            ax.plot(range(len(rows)), [r[key] if r[key] is not None else float("nan") for r in rows],
                    marker="o", label=label)
        ax.set_xticks(range(len(rows)), labels, rotation=30, ha="right")
        ax.set_xlabel("Checkpoints (input order)")
    else:
        width = 0.8 / len(METRICS)
        for i, (key, label) in enumerate(zip(METRICS, metric_labels)):
            indices = [j for j, r in enumerate(rows) if r[key] is not None]
            bars = ax.bar([j + (i - 2) * width for j in indices],
                          [rows[j][key] for j in indices], width=width, label=label)
            if len(rows) <= 3:
                ax.bar_label(bars, fmt="%.1f", fontsize=8, padding=2)
        ax.set_xticks(range(len(rows)), labels, rotation=20, ha="right")
    ax.set_ylabel("Score (%)")
    ax.set_ylim(0, 105)
    ax.set_title("Validation performance" + (" (check comparability)" if not comparable or not complete else ""))
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(args.out / "accuracy.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(max(7, min(18, len(rows) * 1.2 + 4)), 4.5))
    bottom = [0.0] * len(rows)
    for key, label in zip(FLOPS, ("Pretraining", "SFT", "RL")):
        values = [r[key] for r in rows]
        ax.bar(range(len(rows)), values, bottom=bottom, label=label)
        bottom = [a + b for a, b in zip(bottom, values)]
    ax.set_xticks(range(len(rows)), labels, rotation=20, ha="right")
    ax.set_ylabel("Cumulative training FLOPs")
    ax.set_title("Compute by model lineage (not summed across runs)")
    ax.legend()
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(args.out / "compute.png", dpi=200)
    plt.close(fig)
    print(f"Results saved to: {args.out}")


if __name__ == "__main__":
    main()
