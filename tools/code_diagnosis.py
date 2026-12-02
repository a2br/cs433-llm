#!/usr/bin/env python
"""mbpp_easy failures by stage: crash on the visible test (prompt), wrong answer on it, passes it but not the hidden tests.
    .venv/bin/python tools/code_diagnosis.py results/*.full.jsonl   (one file: also prints examples)"""
import ast, json, re, subprocess, sys, collections
items = {json.loads(l)["id"]: json.loads(l) for l in open("data/val/code_val.jsonl")}
PROG = re.compile(r"```(?:python|py)?[^\n]*\n(.*?)(?:```|$)", re.DOTALL)
def run(it, prog, test):
    try:
        p = subprocess.run([sys.executable, "-I", "-c", (it.get("imports") or "") + "\n" + prog + "\n" + test], capture_output=True, text=True, timeout=5)
    except subprocess.TimeoutExpired: return "Timeout"
    if p.returncode == 0: return "ok"
    last = (p.stderr.strip().splitlines() or ["?"])[-1]
    return last.split(":")[0]
for f in sys.argv[1:]:
    rs=[json.loads(l) for l in open(f) if json.loads(l)["subset"]=="mbpp_easy"]
    c=collections.Counter(); errs=collections.Counter(); ex=collections.defaultdict(list)
    for r in rs:
        it=items[r["id"]]; m=PROG.search(r["completion"]); prog=m.group(1) if m else r["completion"]
        full=run(it,prog,it["test"])
        if full=="ok": c["pass"]+=1; continue
        vis=run(it,prog,"\n".join(it["visible_tests"]))
        if vis=="ok": k="passes visible, fails hidden"
        elif vis=="AssertionError": k="wrong answer on visible test"
        else: k="crash on visible test"; errs[vis]+=1
        c[k]+=1; ex[k].append((it,r,vis))
    print(f.split("/")[-1], dict(c), "crashes:", dict(errs))
    if "-v" in sys.argv[0:1] or len(sys.argv)==2:
        for k,v in ex.items():
            for it,r,vis in v[:3]:
                print(f"--- {k} [{vis}] {it['id']}: {it['question']}\n{r['completion'][:500]}\n")
