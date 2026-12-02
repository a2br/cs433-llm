#!/bin/bash
#SBATCH --job-name=d4_sft_probe
#SBATCH --account=cs-433
#SBATCH --qos=academic
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=46G
#SBATCH --time=06:00:00

set -euo pipefail

cd "$HOME/cs433-d4-probe"
source "$HOME/cs433-llm/.venv/bin/activate"

export NANOCHAT_BASE_DIR=/scratch/$USER/cs433/d4_probe
export OMP_NUM_THREADS=1
export RAYON_NUM_THREADS=8
export PYTHONUNBUFFERED=1
export NANOCHAT_SEED=42

RESULTS="$NANOCHAT_BASE_DIR/results"

mkdir -p "$RESULTS/default"
mkdir -p "$RESULTS/new"

echo "Git commit: $(git rev-parse HEAD)"
echo "Base directory: $NANOCHAT_BASE_DIR"

nvidia-smi

# ========================================
# 1. Prepare pretraining datasets
# ========================================

echo "===== STAGE 1: DATA PREPARATION ====="

python -m scripts.prepare_data \
    --config configs/data/d4_probe.json \
    --num-workers 8

# ========================================
# 2. Train the official tokenizer
# ========================================

echo "===== STAGE 2: TOKENIZER ====="

if [ ! -f "$NANOCHAT_BASE_DIR/tokenizer/tokenizer.pkl" ] || \
   [ ! -f "$NANOCHAT_BASE_DIR/tokenizer/token_bytes.pt" ]; then
    python -m scripts.tok_train
fi

# ========================================
# 3. Pretrain the d4 base model
# ========================================

echo "===== STAGE 3: D4 PRETRAINING ====="

python -m scripts.base_train \
    --depth=4 \
    --max-seq-len=1024 \
    --window-pattern=L \
    --mixture=configs/mixtures/p1_web_math_code_33_33_33.json \
    --num-iterations=900 \
    --batch-size=256 \
    --device-batch-size=32 \
    --sample-every=-1 \
    --model-tag=d4_probe_base \
    --run=dummy

# ========================================
# 4. Default SFT
# ========================================

echo "===== STAGE 4: DEFAULT SFT ====="

python -m scripts.chat_sft \
    --source=base \
    --model-tag=d4_probe_base \
    --model-step=900 \
    --output-tag=d4_default \
    --mixture="gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1" \
    --batch-size=512 \
    --device-batch-size=32 \
    --save-every=25 \
    --val-every=-1 \
    --run=dummy

# ========================================
# 5. Evaluate Default SFT
# ========================================

echo "===== STAGE 5: DEFAULT EVALUATION ====="

python -m scripts.evaluate \
    --model sft:d4_default \
    --max-problems -1 \
    --output "$RESULTS/default/summary.json" \
    --save-outputs "$RESULTS/default/outputs.jsonl"

# ========================================
# 6. New SFT
# ========================================

echo "===== STAGE 6: NEW SFT ====="

python -m scripts.chat_sft \
    --source=base \
    --model-tag=d4_probe_base \
    --model-step=900 \
    --output-tag=d4_new \
    --mixture="gsm8k:4,metamathqa:0.5,tinygsm:0.6,mbpp:8,magicoder:1,smoltalk:0.02" \
    --batch-size=512 \
    --device-batch-size=32 \
    --save-every=25 \
    --val-every=-1 \
    --run=dummy

# ========================================
# 7. Evaluate New SFT
# ========================================

echo "===== STAGE 7: NEW EVALUATION ====="

python -m scripts.evaluate \
    --model sft:d4_new \
    --max-problems -1 \
    --output "$RESULTS/new/summary.json" \
    --save-outputs "$RESULTS/new/outputs.jsonl"

echo "===== ALL EXPERIMENTS COMPLETED ====="
