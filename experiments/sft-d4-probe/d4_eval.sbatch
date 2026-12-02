#!/bin/bash
#SBATCH --job-name=d4_eval
#SBATCH --account=cs-433
#SBATCH --qos=academic
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00

set -euo pipefail

cd "$HOME/cs433-d4-probe"
source "$HOME/cs433-llm/.venv/bin/activate"

export NANOCHAT_BASE_DIR=/scratch/$USER/cs433/d4_probe
export OMP_NUM_THREADS=1
export PYTHONUNBUFFERED=1

RESULTS="$NANOCHAT_BASE_DIR/results"

for variant in default new; do

    if [ "$variant" = default ]; then
        steps="25 50 75"
        final=85
    else
        steps="25 50 75 100"
        final=121
    fi

    for step in $steps; do
        padded=$(printf "%06d" "$step")
        DIR="$RESULTS/learning_curves/$variant/step_$padded"
        mkdir -p "$DIR"

        echo "===== $variant: STEP $step ====="

        python -m scripts.evaluate \
            --model "sft:d4_${variant}:$step" \
            --max-problems -1 \
            --batch-size 256 \
            --output "$DIR/summary.json" \
            --save-outputs "$DIR/outputs.jsonl"
    done

    # Reuse the existing final evaluation
    padded=$(printf "%06d" "$final")
    DIR="$RESULTS/learning_curves/$variant/step_$padded"
    mkdir -p "$DIR"

    cp "$RESULTS/$variant/summary.json" "$DIR/"
    cp "$RESULTS/$variant/outputs.jsonl" "$DIR/"

done

echo "===== ALL CHECKPOINT EVALUATIONS COMPLETED ====="
