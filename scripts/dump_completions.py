"""
Full completions of the official solver setup (greedy, 512 tokens), with the official score, for error analysis.
evaluate.py --save-outputs keeps only "#### answer" for math; this keeps the whole text, tool calls included.

python -m scripts.dump_completions --model sft:p1d-333 --out results/p1d-333.full.jsonl
"""
import json
import argparse

import torch

from nanochat.common import compute_init, autodetect_device_type
from nanochat.checkpoint_manager import load_model_spec
from nanochat.inference import MeteredLM, load_solver_class, item_seed
from tasks.eval_suite import load_suite, public_view, score_item
from scripts.evaluate import SOLVER, OFFICIAL_CONFIG

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--out", required=True)
p.add_argument("--suite", default="data/val")
p.add_argument("--batch", type=int, default=128)
args = p.parse_args()

_, _, _, _, device = compute_init(autodetect_device_type())
model, tokenizer, _ = load_model_spec(args.model, device, phase="eval")
lm = MeteredLM(model, tokenizer)
solver = load_solver_class(SOLVER)({"policy": lm}, OFFICIAL_CONFIG)
items = load_suite(args.suite, families=("math", "code"))

with open(args.out, "w", encoding="utf-8") as f, torch.inference_mode():
    for b in range(0, len(items), args.batch):
        batch = items[b:b + args.batch]
        pub = [public_view(it) for it in batch]
        comps = lm.generate_many([lm.render_chat(it["question"]) for it in pub], keys=[it["id"] for it in pub],
                                 max_tokens=OFFICIAL_CONFIG["max_new_tokens"], temperature=0.0,
                                 seeds=[item_seed(it["id"]) for it in pub])
        for it, c in zip(batch, comps):
            text = lm.decode(c[0])
            out = solver.aggregate_math([text]) if it["family"] == "math" else solver.select_code(public_view(it), [text])
            correct, extracted = score_item(it, out)
            f.write(json.dumps({"id": it["id"], "subset": it["subset"], "correct": bool(correct), "tokens": len(c[0]),
                                "extracted": extracted, "question": it["question"], "reference": it.get("answer"),
                                "completion": text}) + "\n")
        print(f"{b + len(batch)}/{len(items)}", flush=True)
