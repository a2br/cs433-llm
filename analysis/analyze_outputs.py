"""Inspect official evaluation records without changing the scorer.

The official solver reduces math completions to final answers when possible and
extracts code programs. Its output is not a raw generation trace. Calculator
markers in retained text are observations, not verified tool calls; their absence
is not evidence of no calculator usage. Metered tokens include prompt tokens.
"""
import argparse
import ast
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

FIELDS = ("id", "family", "subset", "question", "reference", "entry_point",
          "model_output", "extracted", "tokens", "over_allowance",
          "calculator_markers", "auto_error_type", "manual_error_type", "notes")
CALL = re.compile(r"<\|python_start\|>(?:(?!<\|python_start\|>).)*?<\|python_end\|>", re.DOTALL)
NORMALIZED_MATH = re.compile(r"####\s*[-+]?(?:\d+(?:\.\d+)?|\.\d+)\s*")


def read_jsonl(path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def classify(record):
    if record["over_allowance"]:
        return "Over inference allowance"
    if record["family"] == "math":
        return "No extracted answer" if record["extracted"] is None else "Wrong extracted answer"
    if record["family"] != "code":
        return "Unclassified family"
    code = record["extracted"] or ""
    if not code.strip():
        return "Empty code"
    try:
        ast.parse(code)
    except (SyntaxError, ValueError):
        return "Invalid Python syntax"
    return "Parsed Python; failed official evaluation"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("outputs", type=Path)
    parser.add_argument("--suite", type=Path, default=Path("data/val"))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--overwrite", action="store_true", help="Replace existing errors.csv (may erase manual annotations).")
    args = parser.parse_args()
    errors_path = args.out / "errors.csv"
    if errors_path.exists() and not args.overwrite:
        parser.error(f"{errors_path} already exists; use a new --out or --overwrite.")
    questions = {}
    for path in sorted(args.suite.glob("*.jsonl")):
        for item in read_jsonl(path):
            if item["id"] in questions:
                raise ValueError(f"Duplicate suite ID: {item['id']}")
            questions[item["id"]] = item
    if not questions:
        parser.error(f"No questions found in {args.suite}")
    records = list(read_jsonl(args.outputs))
    if not records:
        parser.error("No evaluation records found")
    ids = [r["id"] for r in records]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate evaluation IDs")
    errors = []
    totals = defaultdict(Counter)
    categories = defaultdict(Counter)
    arithmetic = Counter()
    for r in records:
        item = questions.get(r["id"])
        if item is None:
            raise ValueError(f"Evaluation ID not found in suite: {r['id']}")
        if (item["family"], item["subset"]) != (r["family"], r["subset"]):
            raise ValueError(f"Suite metadata mismatch: {r['id']}")
        output = r["output"] or ""
        key = f"{r['family']}/{r['subset']}"
        totals[key]["n"] += 1
        totals[key]["correct"] += int(r["correct"])
        totals[key]["metered_tokens"] += r["tokens"]
        totals[key]["over_allowance"] += int(r["over_allowance"])
        markers = None
        if r["family"] == "math" and not NORMALIZED_MATH.fullmatch(output.strip()):
            markers = len(CALL.findall(output))
        if key == "math/arithmetic":
            arithmetic["n"] += 1
            arithmetic["answer_only_outputs"] += int(markers is None)
            if markers is not None:
                arithmetic["outputs_with_observed_markers"] += int(markers > 0)
                arithmetic["observed_marker_pairs"] += markers
        if r["correct"]:
            continue
        error_type = classify(r)
        categories[key][error_type] += 1
        errors.append({"id": r["id"], "family": r["family"], "subset": r["subset"],
                       "question": item["question"], "reference": item.get("answer", item.get("test", "")),
                       "entry_point": item.get("entry_point", ""), "model_output": output,
                       "extracted": r["extracted"], "tokens": r["tokens"], "over_allowance": r["over_allowance"],
                       "calculator_markers": markers, "auto_error_type": error_type,
                       "manual_error_type": "", "notes": ""})
    args.out.mkdir(parents=True, exist_ok=True)
    with errors_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(errors)
    subsets = {}
    for key, counts in sorted(totals.items()):
        n, correct = counts["n"], counts["correct"]
        subsets[key] = {"n": n, "correct": correct, "errors": n - correct, "accuracy": correct / n,
                        "mean_metered_tokens": counts["metered_tokens"] / n,
                        "over_allowance": counts["over_allowance"], "error_types": dict(categories[key])}
    summary = {"num_problems": len(records), "num_errors": len(errors), "subsets": subsets,
               "arithmetic_markers": {k: arithmetic[k] for k in ("n", "answer_only_outputs",
                                        "outputs_with_observed_markers", "observed_marker_pairs")},
               "limitations": ["Solver output may omit original reasoning and tool calls.",
                               "Observed markers are not a calculator usage rate or verified executions.",
                               "Metered tokens include prompt tokens; not a generation length or truncation measure.",
                               "Automatic labels are preliminary, not root-cause diagnoses."]}
    (args.out / "error_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Total evaluated: {len(records)}; total errors: {len(errors)}")
    print(f"Arithmetic: {arithmetic['n']} problems; {arithmetic['answer_only_outputs']} answer-only outputs; "
          f"{arithmetic['observed_marker_pairs']} retained marker pairs (not actual tool-use rate)")
    print(f"Results saved to: {args.out}")


if __name__ == "__main__":
    main()
