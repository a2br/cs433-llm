import argparse
import ast
import csv
import json
import re
from collections import Counter
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("outputs")
parser.add_argument("--suite", default="data/val")
parser.add_argument("--out", required=True)
args = parser.parse_args()

# Load original validation questions
questions = {}

for path in Path(args.suite).glob("*.jsonl"):
    for line in path.read_text().splitlines():
        if line.strip():
            item = json.loads(line)
            questions[item["id"]] = item

# Load model outputs
records = [
    json.loads(line)
    for line in Path(args.outputs).read_text().splitlines()
    if line.strip()
]

errors = []
counts = Counter()
arithmetic_calls = []

for r in records:
    item = questions[r["id"]]
    output = r["output"] or ""

    # Count apparent calculator-call markers
    calls = len(re.findall(
        r"<\|python_start\|>.*?<\|python_end\|>",
        output,
        flags=re.DOTALL,
    ))

    if r["subset"] == "arithmetic":
        arithmetic_calls.append(calls)

    if r["correct"]:
        continue

    counts[r["subset"]] += 1

    # Preliminary automatic classification
    if r["family"] == "math":
        error_type = (
            "No extracted answer"
            if r["extracted"] is None
            else "Wrong numerical answer"
        )
    else:
        try:
            code = r["extracted"] or ""
            if not code.strip():
                error_type = "Empty code"
            else:
                ast.parse(code)
                error_type = "Executable syntax; failed evaluation"
        except (SyntaxError, ValueError):
            error_type = "Invalid Python syntax"

    errors.append({
        "id": r["id"],
        "subset": r["subset"],
        "question": item["question"],
        "reference": item.get("answer", item.get("test", "")),
        "model_output": output,
        "extracted": r["extracted"],
        "tokens": r["tokens"],
        "calculator_markers": calls,
        "auto_error_type": error_type,
        "manual_error_type": "",
        "notes": "",
    })

out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)

if errors:
    with open(out / "errors.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(errors[0]))
        writer.writeheader()
        writer.writerows(errors)

print("Total evaluated:", len(records))
print("Total errors:", len(errors))

for subset, count in sorted(counts.items()):
    print(subset, ":", count)

print("Arithmetic problems:", len(arithmetic_calls))
print("Arithmetic calculator markers:", sum(arithmetic_calls))
print("Arithmetic problems with markers:",
      sum(n > 0 for n in arithmetic_calls))

print("Results saved to:", out)
