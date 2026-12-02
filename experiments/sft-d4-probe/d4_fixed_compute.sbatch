#!/bin/bash
#SBATCH --job-name=d4_fixed
#SBATCH --account=cs-433
#SBATCH --qos=academic
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00

set -euo pipefail

cd "$HOME/cs433-d4-probe"
source "$HOME/cs433-llm/.venv/bin/activate"

export NANOCHAT_BASE_DIR=/scratch/$USER/cs433/d4_probe
export OMP_NUM_THREADS=1
export PYTHONUNBUFFERED=1
export NANOCHAT_SEED=42

RESULTS="$NANOCHAT_BASE_DIR/results/fixed_compute"

for variant in default new; do

    if [ "$variant" = default ]; then
        MIX="gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1"
    else
        MIX="gsm8k:4,metamathqa:0.5,tinygsm:0.6,mbpp:8,magicoder:1,smoltalk:0.02"
    fi

    TAG="d4_fixed_${variant}"

    echo "===== TRAINING: $TAG ====="

    python -m scripts.chat_sft \
        --source=base \
        --model-tag=d4_probe_base \
        --model-step=900 \
        --output-tag="$TAG" \
        --mixture="$MIX" \
        --num-iterations=75 \
        --batch-size=512 \
        --device-batch-size=32 \
        --load-optimizer=1 \
        --init-lr-frac=0.8 \
        --warmup-ratio=0.0 \
        --warmdown-ratio=0.5 \
        --final-lr-frac=0.0 \
        --save-every=25 \
        --val-every=-1 \
        --run=dummy

    echo "===== EVALUATION: $TAG ====="

    for step in 25 50 75; do

        padded=$(printf "%06d" "$step")
        DIR="$RESULTS/$variant/step_$padded"
        mkdir -p "$DIR"

        python -m scripts.evaluate \
            --model "sft:$TAG:$step" \
            --max-problems -1 \
            --batch-size 256 \
            --output "$DIR/summary.json" \
            --save-outputs "$DIR/outputs.jsonl"

    done

done

echo "===== FIXED COMPUTE EXPERIMENT COMPLETED ====="
