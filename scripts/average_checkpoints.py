"""
Average the weights of checkpoints of our own runs (uniform mean) into one checkpoint with a complete ledger.

python -m scripts.average_checkpoints --inputs rl:d14-x:800,rl:d14-x:1000,rl:d14-x:1200 --output-tag d14-x-avg

Checkpoints of one run share its lineage: the run counts once, at its latest averaged step. Checkpoints of different
runs (e.g. two RL runs from one SFT checkpoint) add up: every stage that produced any of the weights is in the ledger.
"""
import os
import json
import argparse

import torch

from nanochat.checkpoint_manager import checkpoint_dir_of, find_last_step, load_checkpoint, save_checkpoint
from nanochat.compute import TOTAL_BUDGET_FLOPS


def stage_key(stage):
    """Saves of one run differ only by step: same stage type, tag, run and parent."""
    return json.dumps([stage["stage"], stage.get("model_tag"), stage.get("run"), stage.get("parent"), stage.get("init_from")])


def merge_ledgers(ledgers):
    """Union of the stages of all ledgers. A run that appears at several steps counts once, at its largest FLOPs."""
    stages = {}
    for ledger in ledgers:
        for stage in ledger["stages"]:
            key = stage_key(stage)
            if key not in stages or stage["flops"] > stages[key]["flops"]:
                stages[key] = dict(stage)
    merged = list(stages.values())
    return {"stages": merged, "train_flops": float(sum(s["flops"] for s in merged))}


def average_states(states):
    """Mean in fp32, cast back to the dtype of the first state (embeddings are bf16)."""
    out = {}
    for name, first in states[0].items():
        assert all(s[name].shape == first.shape for s in states), f"shape mismatch: {name}"
        out[name] = (sum(s[name].float() for s in states) / len(states)).to(first.dtype)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--inputs", required=True, help="comma-separated <source>:<tag>[:<step>], source sft or rl")
    p.add_argument("--output-tag", required=True)
    args = p.parse_args()

    states, metas, specs = [], [], []
    for spec in args.inputs.split(","):
        source, tag, *step = spec.strip().split(":")
        directory = checkpoint_dir_of(source, tag)
        step = int(step[0]) if step else find_last_step(directory)
        state, _, meta = load_checkpoint(directory, step, torch.device("cpu"))
        states.append({k.removeprefix("_orig_mod."): v for k, v in state.items()})
        metas.append(meta)
        specs.append((source, tag, step))
    assert len(specs) > 1 and len({s for s, _, _ in specs}) == 1, "average checkpoints of one stage"
    assert all(m["model_config"] == metas[0]["model_config"] for m in metas), "different architectures"

    ledger = merge_ledgers([m["compute_ledger"] for m in metas])
    meta = {"model_config": metas[0]["model_config"], "compute_ledger": ledger,
            "averaged_from": [f"{s}:{t}:{n}" for s, t, n in specs]}
    out_dir = checkpoint_dir_of(specs[0][0], args.output_tag)
    assert not os.path.exists(out_dir), f"{out_dir} exists"
    save_checkpoint(out_dir, max(n for _, _, n in specs), average_states(states), None, meta)
    print(f"{out_dir}: mean of {len(specs)} checkpoints, {ledger['train_flops']:.3e} FLOPs "
          f"({100 * ledger['train_flops'] / TOTAL_BUDGET_FLOPS:.1f}% of B)")


if __name__ == "__main__":
    main()
