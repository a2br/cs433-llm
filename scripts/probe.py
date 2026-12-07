"""
Diagnostics on the validation suite (evaluation only), less noisy than one greedy answer per problem:
  greedy   official setup
  sampled  mean accuracy of K answers at temperature T (expected accuracy of the policy that RL trains)
  swapped  the same problems in the other format: word problems of `math` asked as solution(), python_math asked as
           plain questions. Skill without the native format.

python -m scripts.probe --models rl:d14-x sft:d14-x --out results/probe.jsonl
"""
import re
import json
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import torch

from nanochat.common import compute_init, autodetect_device_type
from nanochat.checkpoint_manager import load_model_spec
from nanochat.inference import MeteredLM, item_seed
from tasks.eval_suite import load_suite, extract_program, extract_math_answer, math_answers_match, render_python_math_question, run_tests

PYTHON_MATH_ANSWER = re.compile(r"- \((.+?)\)\) <=")


def swapped_items(items):
    out = []
    for it in items:
        if it["family"] == "math":
            ref = float(it["answer"].replace(",", ""))
            test = f"_answer = solution()\nassert abs(float(_answer) - ({ref!r})) <= 1e-6 * max(1.0, abs({ref!r}))\n"
            out.append({"id": it["id"] + "/as_python", "family": "code", "subset": it["subset"] + "→python",
                        "question": render_python_math_question(it["question"]), "test": test, "imports": ""})
        elif it["subset"] == "python_math":
            out.append({"id": it["id"] + "/as_math", "family": "math", "subset": "python_math→math",
                        "question": it["prompt"], "answer": PYTHON_MATH_ANSWER.search(it["test"]).group(1)})
    return out


def score(item, text):
    if item["family"] == "math":
        return math_answers_match(extract_math_answer(text), item["answer"])
    code = extract_program(text)
    return bool(code.strip()) and run_tests(item, code, item["test"], timeout=10.0)


def run(lm, items, num_samples, temperature, batch, max_tokens, pool):
    acc = defaultdict(list)
    lm.reset()
    for b in range(0, len(items), batch):
        part = items[b:b + batch]
        comps = lm.generate_many([lm.render_chat(it["question"]) for it in part], keys=[it["id"] for it in part],
                                 num_samples=num_samples, max_tokens=max_tokens, temperature=temperature,
                                 seeds=[item_seed(it["id"]) for it in part])
        jobs = [(it, lm.decode(c)) for it, cs in zip(part, comps) for c in cs]
        for (it, _), ok in zip(jobs, pool.map(lambda j: score(*j), jobs)):
            acc[it["subset"]].append(ok)
    return {k: round(100 * sum(v) / len(v), 2) for k, v in acc.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--suite", default="data/val")
    p.add_argument("--samples", type=int, default=8)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--no-swapped", action="store_true")
    args = p.parse_args()
    _, _, _, _, device = compute_init(autodetect_device_type())
    items = load_suite(args.suite, families=("math", "code"))
    pool = ThreadPoolExecutor(max_workers=8)
    for spec in args.models:
        model, tokenizer, _ = load_model_spec(spec, device, phase="eval")
        lm = MeteredLM(model, tokenizer)
        with torch.inference_mode():
            rec = {"model": spec, "greedy": run(lm, items, 1, 0.0, 128, 512, pool)}
            rec["sampled"] = run(lm, items, args.samples, args.temperature, 32, 256, pool)
            if not args.no_swapped:
                rec["swapped"] = run(lm, swapped_items(items), 1, 0.0, 128, 512, pool)
        for mode in ("greedy", "sampled"):
            subsets = [v for k, v in rec[mode].items()]
            rec[f"{mode}_score"] = round(sum(subsets) / len(subsets), 2)
        with open(args.out, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(json.dumps(rec, ensure_ascii=False), flush=True)
        del model, lm
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
