#!/bin/bash
# =============================================================================
# Pretraining runs of the experiments: a model of DEPTH layers on a mixture, then a readout SFT (default: the V0 recipe)
# and the validation suite. First the d8 proxy of experiments/pt-p1-mix.md (only MIX changes within a comparison); later
# the 12- and 14-layer models, among them d14-333, the pretrained model of the submitted one (experiments/RUNS.md).
#
#   tools/kuma-submit --runner runs/pt_proxy.sh --after <prep job> TAG=p1a-web MIX=configs/mixtures/baseline.json
#
# Needs the data of DATA_CONFIG built first (runs/prep_data.sh), so that parallel runs never build data at once.
# =============================================================================
set -e
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat}"
WANDB_RUN="${WANDB_RUN:-dummy}"
TAG="${TAG:?set TAG}"                  # base and SFT checkpoint tag
MIX="${MIX:?set MIX}"                  # pretraining mixture (json file or inline)
DATA_CONFIG="${DATA_CONFIG:-configs/data/pt_mix.json}"
DEPTH="${DEPTH:-8}"
ASPECT="${ASPECT:-64}"                 # model_dim = DEPTH x ASPECT, rounded up to HEAD_DIM
HEAD_DIM="${HEAD_DIM:-128}"
SFT_MIX="${SFT_MIX:-gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1}"   # readout SFT (default: V0 recipe); none: pretraining only
ITERS="${ITERS:-3200}"                 # d8: 3200 x 256 x 1024 = 0.84B tokens = 20 tokens/param (scripts.plan_budget)
BATCH="${BATCH:-256}"
# NANOCHAT_SEED=<n> (env) gives a seed replicate: another weight init, same data order
VAL_SOURCES="${VAL_SOURCES:-fineweb,finemath,codeparrot}"   # fixed per-source val bpb, the main metric
SAVE_EVERY="${SAVE_EVERY:--1}"         # long runs: checkpoint every N steps
PT_ARGS="${PT_ARGS:-}"                 # extra base_train flags, e.g. "--doc-windows 8"
RESUME="${RESUME:--1}"                 # resume base_train from this step (needs SAVE_EVERY in the first job)

command -v uv &> /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
[ -d ".venv" ] || uv venv
uv sync --extra gpu
source .venv/bin/activate

# refuses to train on sources that are not built; a no-op when prep_data.sh already built them
python -m scripts.prepare_data --config "$DATA_CONFIG"
[ -f "$NANOCHAT_BASE_DIR/tokenizer/tokenizer.pkl" ] || { echo "no tokenizer: run runs/prep_data.sh first"; exit 1; }

python -m scripts.base_train \
    --depth=$DEPTH --aspect-ratio=$ASPECT --head-dim=$HEAD_DIM --max-seq-len=1024 --window-pattern=L \
    --mixture="$MIX" \
    --num-iterations=$ITERS --batch-size=$BATCH \
    --device-batch-size=32 \
    --val-sources="$VAL_SOURCES" \
    --save-every=$SAVE_EVERY --resume-from-step=$RESUME $PT_ARGS \
    --model-tag=$TAG --run=$WANDB_RUN

[ "$SFT_MIX" = none ] && exit 0

# readout SFT, V0 recipe by default (512 sequences per step as in V0, not the d8 pretraining batch)
python -m scripts.chat_sft \
    --model-tag=$TAG --output-tag=$TAG \
    --mixture="$SFT_MIX" \
    --batch-size=512 --device-batch-size=32 \
    --val-every=0 --save-every=-1 \
    --run=$WANDB_RUN

python -m scripts.evaluate --model sft:$TAG --output results/${TAG}.json
python -m scripts.dump_completions --model sft:$TAG --out results/${TAG}.full.jsonl   # tools/failure_modes.py
