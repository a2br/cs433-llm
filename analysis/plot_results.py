import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser()
parser.add_argument("summaries", nargs="+")
parser.add_argument("--out", required=True)
args = parser.parse_args()

out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)

subsets = [
    "math/arithmetic",
    "math/gsm8k_easy",
    "code/python_math",
    "code/mbpp_easy",
]

rows = []

for path in args.summaries:
    data = json.loads(Path(path).read_text())
    summary = data["summary"]
    budget = data["budget"]

    row = {"model": data["model"]}

    for subset in subsets:
        row[subset] = 100 * summary["subsets"][subset]["accuracy"]

    row["final_score"] = 100 * summary["final_score"]
    row["pretrain_flops"] = budget["pretrain_flops"]
    row["sft_flops"] = budget["sft_flops"]
    row["rl_flops"] = budget["rl_flops"]
    row["total_flops"] = budget["total_flops"]
    row["budget_pct"] = 100 * budget["fraction_of_budget"]
    rows.append(row)

# Export results table
with open(out / "scores.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

# Plot accuracy
plt.figure(figsize=(9, 5))

if len(rows) == 1:
    names = [s.split("/")[-1] for s in subsets]
    names.append("final_score")
    values = [rows[0][s] for s in subsets]
    values.append(rows[0]["final_score"])
    bars = plt.bar(names, values)
    plt.bar_label(bars, fmt="%.2f%%")
else:
    for key in subsets + ["final_score"]:
        plt.plot(
            range(len(rows)),
            [r[key] for r in rows],
            marker="o",
            label=key.split("/")[-1],
        )
    plt.xticks(range(len(rows)),
               [r["model"] for r in rows],
               rotation=45)
    plt.legend()

plt.ylabel("Accuracy (%)")
plt.ylim(0, 105)
plt.title("Validation Performance")
plt.tight_layout()
plt.savefig(out / "accuracy.png", dpi=200)
plt.close()

# Plot training compute
plt.figure(figsize=(7, 4))
latest = rows[-1]
plt.bar(
    ["Pretraining", "SFT", "RL"],
    [latest["pretrain_flops"],
     latest["sft_flops"],
     latest["rl_flops"]]
)
plt.ylabel("Training FLOPs")
plt.title("Compute Allocation")
plt.tight_layout()
plt.savefig(out / "compute.png", dpi=200)
plt.close()

print("Results saved to:", out)
