#!/usr/bin/env bash
# Run from the cs433-llm repo on a Kuma GPU node with runs/kuma.sbatch.
set -euo pipefail

: "${NANOCHAT_BASE_DIR:?Set NANOCHAT_BASE_DIR to the directory containing the tokenizer and checkpoints}"
: "${SFT_TAG:?Set SFT_TAG to the checkpoint tag}"
: "${SFT_STEP:?Set SFT_STEP to the exact checkpoint step}"
: "${RL_TAG:?Set a unique RL_TAG for this run}"

math_tokens="${RL_MATH_TOKENS:-1e7}"
code_tokens="${RL_CODE_TOKENS:-1e7}"
wandb_run="${WANDB_RUN:-dummy}"

if [[ ! "$SFT_STEP" =~ ^[0-9]+$ ]]; then
    echo 'SFT_STEP must be a nonnegative integer.' >&2
    exit 2
fi
printf -v step_file '%06d' "$((10#$SFT_STEP))"
sft_dir="$NANOCHAT_BASE_DIR/chatsft_checkpoints/$SFT_TAG"
for required_file in "$sft_dir/model_$step_file.pt" "$sft_dir/meta_$step_file.json" \
    "$NANOCHAT_BASE_DIR/tokenizer/tokenizer.pkl"; do
    if [[ ! -r "$required_file" ]]; then
        printf 'Missing or unreadable file: %s\n' "$required_file" >&2
        exit 2
    fi
done
if [[ -e "$NANOCHAT_BASE_DIR/chatrl_checkpoints/$RL_TAG" ]]; then
    printf 'Choose a new RL_TAG: %s already exists.\n' "$RL_TAG" >&2
    exit 2
fi



uv sync --extra gpu
python_bin=".venv/bin/python"
mkdir -p results
before="${BEFORE_JSON:-results/${RL_TAG}-before.json}"
after="results/${RL_TAG}-after.json"



if [[ ! -s "$before" ]]; then
    "$python_bin" -m scripts.evaluate \
        --device-type cuda \
        --model "sft:$SFT_TAG:$SFT_STEP" \
        --output "$before"
fi
"$python_bin" -m scripts.prepare_data --rl --num-workers 4
"$python_bin" -m scripts.chat_rl --device-type cuda --source sft \
    --model-tag "$SFT_TAG" --model-step "$SFT_STEP" --output-tag "$RL_TAG" \
    --math-tokens "$math_tokens" --code-tokens "$code_tokens" --run "$wandb_run"
"$python_bin" -m scripts.evaluate --device-type cuda --model "rl:$RL_TAG" \
    --output "$after"

"$python_bin" - "$before" "$after" <<'PY'



import json
import sys

with open(sys.argv[1], encoding="utf-8") as handle:
    before = json.load(handle)["summary"]
with open(sys.argv[2], encoding="utf-8") as handle:
    after = json.load(handle)["summary"]


def print_score(name, first, second):
    print(f"{name:>22}  {100 * first:7.2f}  {100 * second:7.2f}  {100 * (second - first):+7.2f}")


print(f"{'Validation':>22}  {'Before':>7}  {'After':>7}  {'Delta':>7}")
for name, subset in before["subsets"].items():
    print_score(name, subset["accuracy"], after["subsets"][name]["accuracy"])
print_score("Final score", before["final_score"], after["final_score"])
PY
