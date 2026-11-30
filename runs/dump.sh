#!/bin/bash
# Full completions for error analysis: MODELS="sft:p1d-333 rl:p1d-333-code" (see scripts/dump_completions.py)
set -e
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat}"
command -v uv &> /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
[ -d ".venv" ] || uv venv
uv sync --extra gpu
source .venv/bin/activate
for m in ${MODELS:?set MODELS}; do
    python -m scripts.dump_completions --model "$m" --out "results/${m//:/_}.full.jsonl"
done
