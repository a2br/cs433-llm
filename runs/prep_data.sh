#!/bin/bash
# Build the data of a data config once, before the training jobs that use it (CPU work: download + decontamination).
#   tools/kuma-submit --runner runs/prep_data.sh --time 03:00:00 --name prep DATA_CONFIG=configs/data/pt_mix.json
set -e
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat}"
DATA_CONFIG="${DATA_CONFIG:-configs/data/pt_mix.json}"
command -v uv &> /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
[ -d ".venv" ] || uv venv
uv sync --extra gpu
source .venv/bin/activate
python -m scripts.prepare_data --config "$DATA_CONFIG"
if [ -n "${RL:-}" ]; then python -m scripts.prepare_data --rl; fi   # RL=1: also the fixed RL problems
[ -f "$NANOCHAT_BASE_DIR/tokenizer/tokenizer.pkl" ] || python -m scripts.tok_train
python -m scripts.prepare_data --list
