#!/usr/bin/env python
"""Failure-mode summary of scripts/dump_completions.py outputs: tools/failure_modes.py results/*.full.jsonl
Code programs are re-run against the hidden tests locally (run with .venv/bin/python: MBPP+ tests need numpy)."""
import ast, json, re, subprocess, sys, collections

items = {json.loads(l)["id"]: json.loads(l) for l in open("data/val/code_val.jsonl")}
PROG = re.compile(r"```(?:python|py)?[^\n]*\n(.*?)(?:```|$)", re.DOTALL)

def code_mode(it, text):
    m = PROG.search(text)
    prog = m.group(1) if m else text
    try:
        tree = ast.parse(prog)
    except SyntaxError:
        return "syntax/garbled"
    if it["entry_point"] not in {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}:
        return "no entry fn"
    try:
        p = subprocess.run([sys.executable, "-I", "-c", (it.get("imports") or "") + "\n" + prog + "\n" + it["test"]],
                           capture_output=True, text=True, timeout=5)
    except subprocess.TimeoutExpired:
        return "timeout"
    if p.returncode == 0:
        return "pass"
    return "wrong answer" if "AssertionError" in p.stderr.strip().splitlines()[-1] else "runtime error"

for f in sys.argv[1:]:
    rs = [json.loads(l) for l in open(f)]
    print(f)
    for s in ["arithmetic", "gsm8k_easy", "python_math", "mbpp_easy"]:
        v = [r for r in rs if r["subset"] == s]
        acc = sum(r["correct"] for r in v) / len(v)
        cap = sum(r["tokens"] >= 512 for r in v) / len(v)
        line = f"  {s:12s} acc {acc:.2f}  at 512 cap {cap:.2f}"
        if s in ("arithmetic", "gsm8k_easy"):
            t = [r for r in v if "<|python_start|>" in r["completion"]]
            n = [r for r in v if r not in t]
            line += f"  calc used {len(t)/len(v):.2f}  acc w/ calc {sum(r['correct'] for r in t)}/{len(t)}  w/o {sum(r['correct'] for r in n)}/{len(n)}"
        else:
            c = collections.Counter(code_mode(items[r["id"]], r["completion"]) for r in v)
            line += "  " + ", ".join(f"{k} {v_/len(v):.2f}" for k, v_ in c.most_common())
        print(line)
