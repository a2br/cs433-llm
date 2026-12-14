#!/usr/bin/env python
"""Which capability fails on math (arithmetic, gsm8k_easy)? For scripts/dump_completions.py outputs.

    tools/math_diagnosis.py results/*.full.jsonl

Each answer goes to the first stage that broke, in pipeline order:
  correct
  1 tool decision     no calculator call at all
  2 invented numbers  a call uses a number that is neither in the question nor in an earlier calculator output
                      (misread, or computed in the head and wrong; gsm8k: small constants such as 2, 12, 60, 100 count as grounded: "twice", "dozen", "hour", "percent")
  3 calculator syntax a call the calculator could not evaluate (empty output)
  4 copying           the number written right after a tool output differs from that output
  5 stopping          some calculator output equals the reference, but the final answer differs
  6 plan              grounded numbers, clean calls, but the wrong operations
"""
import json
import re
import sys
import collections

CALL = re.compile(r"<\|python_start\|>(.*?)<\|python_end\|>(?:<\|output_start\|>(.*?)<\|output_end\|>([^<\n]{0,20}))?", re.S)
NUM = re.compile(r"\d+(?:\.\d+)?")
CONSTANTS = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 24, 30, 52, 60, 100, 365, 1000}
STAGES = ["correct", "1 tool decision", "2 invented numbers", "3 calculator syntax", "4 copying", "5 stopping", "6 plan"]


def num(x):
    try:
        return float(str(x).replace(",", "").strip().rstrip("."))
    except ValueError:
        return None


def diagnose(r):
    if r["correct"]:
        return "correct"
    calls = CALL.findall(r["completion"])
    if not calls:
        return "1 tool decision"
    known = {num(n) for n in NUM.findall(r["question"].replace(",", ""))}
    if r["subset"] == "gsm8k_easy":
        known |= CONSTANTS
    ref = num(r["reference"])
    for expr, out, after in calls:  # in order: the first event decides
        if any(num(n) not in known for n in NUM.findall(expr.replace(",", ""))):
            return "2 invented numbers"
        if not (out or "").strip():
            return "3 calculator syntax"
        m = NUM.match(after.strip().lstrip("$").replace(",", ""))
        if m and num(out) is not None and num(m.group()) != num(out):
            return "4 copying"
        if num(out) == ref:
            return "5 stopping"  # reached the answer, then went on to another one
        if num(out) is not None:
            known.add(num(out))
    return "6 plan"


rows = []
for f in sys.argv[1:]:
    recs = [json.loads(l) for l in open(f)]
    name = f.split("/")[-1].replace(".full.jsonl", "")
    for sub in ("arithmetic", "gsm8k_easy"):
        v = [r for r in recs if r["subset"] == sub]
        c = collections.Counter(diagnose(r) for r in v)
        rows.append((name, sub, len(v), c))

print(f"{'model':22s} {'subset':11s} " + " ".join(f"{s.split(' ', 1)[-1][:10]:>10s}" for s in STAGES))
for name, sub, n, c in rows:
    print(f"{name:22s} {sub:11s} " + " ".join(f"{100 * c[s] / n:9.0f}%" for s in STAGES))
