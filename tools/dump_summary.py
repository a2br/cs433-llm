"""Scores, calculator-format damage and inverse-question accuracy from scripts/dump_completions.py outputs.

    tools/dump_summary.py results/*.full.jsonl

Dump scores differ from the official evaluator by up to ~1.4 points: quote results/*.json, not these.
dbl: % of answers with a doubled <|python_start|> (arithmetic, gsm8k). cut512: % of arithmetic answers at the token limit.
"""
import json,sys,re,os,collections
S=["mbpp_easy","python_math","arithmetic","gsm8k_easy"]
INV=re.compile(r"had some|originally|initially|at first|in the beginning",re.I)
print(f"{'model':36s} score  mbpp /  py  / arith/ gsm  | dbl ar/gsm | cut512 ar | py inv / other | %B")
for f in sys.argv[1:]:
    c=collections.defaultdict(list)
    for l in open(f):
        r=json.loads(l); c[r["subset"].split("/")[-1]].append(r)
    p=lambda v:100*sum(map(bool,v))/max(1,len(v))
    a=[p([r["correct"] for r in c[s]]) for s in S]
    d=[p(["<|python_start|><|python_start|>" in r["completion"] for r in c[s]]) for s in S[2:]]
    cut=p([r["tokens"]>=500 for r in c["arithmetic"]])
    i=p([r["correct"] for r in c["python_math"] if INV.search(r["question"])]); o=p([r["correct"] for r in c["python_math"] if not INV.search(r["question"])])
    j=f.replace(".full.jsonl",".json"); b=""
    if os.path.exists(j): b=f"{100*json.load(open(j))['budget']['fraction_of_budget']:.1f}"
    print(f"{os.path.basename(f).replace('.full.jsonl',''):36s} {sum(a)/4:5.2f}  "+" / ".join(f"{x:4.1f}" for x in a)+f" | {d[0]:3.0f} {d[1]:3.0f} | {cut:3.0f} | {i:3.0f} / {o:3.0f} | {b}")
