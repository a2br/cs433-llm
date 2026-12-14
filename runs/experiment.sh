#!/bin/bash
# =============================================================================
# Rebuilds our submitted model from scratch and packages it in submission/.
#
#   data, tokenizer -> pretraining: 14 layers on web, math and code text
#   -> SFT stage 1: solutions in Python and in words -> SFT stage 2: calculator format -> RL -> evaluation, packaging
#
#   bash runs/experiment.sh                 # 1 GPU
#   NPROC=4 bash runs/experiment.sh         # 4 GPUs on one node
#
# About 7 h on one L40S (45 GB) and 78% of the compute budget. Two runs land a few points apart (GPU nondeterminism).
# Every setting can be overridden from the environment for a test at small scale.
# =============================================================================
set -eo pipefail
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat}"
NPROC="${NPROC:-1}"
WANDB_RUN="${WANDB_RUN:-dummy}"
TAG="${TAG:-final}"                    # tag of the checkpoints of every stage
OUT="${OUT:-submission}"
DBS="${DBS:-32}"                       # sequences per GPU and micro-batch: lower it if out of memory (same FLOPs)

# The recipe
DATA_CONFIG="${DATA_CONFIG:-configs/data/submission.json}"
DEPTH="${DEPTH:-14}"                   # 14 layers x 896
PT_MIX="${PT_MIX:-configs/mixtures/d14_web_math_code_33_33_33.json}"
PT_STEPS="${PT_STEPS:-4666}"           # length of the learning rate, momentum and weight decay schedules
PT_STOP="${PT_STOP:-3000}"             # pretraining ends here, to leave budget for the SFT
SFT1_MIX="${SFT1_MIX:-tinygsm_xl:2,magicoder:1,smoltalk_py:1,metamath_new:2,metamath_bwd:1}"   # source:passes
SFT2_MIX="${SFT2_MIX:-gsm8k:3,gsm8k_short:2,mbpp:4,tinygsm_xl:0.05}"
RL_TOKENS="${RL_TOKENS:-1e7}"          # for math, and the same for code

mkdir -p "$NANOCHAT_BASE_DIR" results
command -v uv &> /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
[ -d ".venv" ] || uv venv
uv sync --extra "${TORCH_EXTRA:-gpu}"  # cpu on a laptop
source .venv/bin/activate

if [ "$NPROC" -gt 1 ]; then LAUNCH="torchrun --standalone --nproc_per_node=$NPROC -m"; SEP="--"; else LAUNCH="python -m"; SEP=""; fi

# Step 1: data (download, filters of my_filters.py, deduplication, decontamination)
python -m scripts.prepare_data --config "$DATA_CONFIG"
python -m scripts.prepare_data --rl

# Step 2: tokenizer (fixed)
python -m scripts.tok_train

# Step 3: pretraining
$LAUNCH scripts.base_train $SEP --model-tag="$TAG" --run="$WANDB_RUN" \
    --depth="$DEPTH" --max-seq-len=1024 --window-pattern=L --mixture="$PT_MIX" \
    --num-iterations="$PT_STEPS" --stop-at-step="$PT_STOP" --batch-size=512 --device-batch-size="$DBS"

# Step 4: SFT stage 1, learn to solve problems. Keeps the optimizer state of the pretraining.
$LAUNCH scripts.chat_sft $SEP --model-tag="$TAG" --output-tag="$TAG-stage1" --run="$WANDB_RUN" \
    --mixture="$SFT1_MIX" --init-lr-frac=0.8 --batch-size=512 --device-batch-size="$DBS" --val-every=-1

# Step 5: SFT stage 2, about 100 small steps in the format of the calculator problems
$LAUNCH scripts.chat_sft $SEP --source=sft --model-tag="$TAG-stage1" --output-tag="$TAG" --run="$WANDB_RUN" \
    --mixture="$SFT2_MIX" --init-lr-frac=0.3 --unembedding-lr=0.008 --batch-size=128 --device-batch-size="$DBS" --val-every=-1

# Step 6: RL (fixed algorithm and problems)
$LAUNCH scripts.chat_rl $SEP --model-tag="$TAG" --math-tokens="$RL_TOKENS" --code-tokens="$RL_TOKENS" --run="$WANDB_RUN"

# Step 7: package the model, then evaluate the package on the validation suite, like the graders
python -m scripts.make_submission --model "rl:$TAG" --runner runs/experiment.sh --data-card configs/data_card.json --out "$OUT"
NANOCHAT_ATTN=sdpa python -m scripts.check_flops --depth "$DEPTH"   # runs on CPU, where FA3 has no kernel
$LAUNCH scripts.evaluate $SEP --submission "$OUT" --output "results/$TAG.json" --save-outputs "results/$TAG.jsonl"
