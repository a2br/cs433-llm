#!/bin/bash
# Diagnostics on existing checkpoints (scripts/probe.py), optionally after averaging some (scripts/average_checkpoints.py).
#   AVERAGE="<out tag>=<spec>,<spec> ..."  MODELS="rl:tag sft:tag ..."  OUT=results/probe.jsonl
set -e
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat}"
command -v uv &> /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
[ -d ".venv" ] || uv venv
uv sync --extra gpu
source .venv/bin/activate
for avg in ${AVERAGE:-}; do
    tag="${avg%%=*}"
    [ -d "$NANOCHAT_BASE_DIR/chatrl_checkpoints/$tag" ] || python -m scripts.average_checkpoints --inputs "${avg#*=}" --output-tag "$tag"
done
python -m scripts.probe --models ${MODELS:?set MODELS} --out "${OUT:-results/probe.jsonl}" ${PROBE_ARGS:-}
