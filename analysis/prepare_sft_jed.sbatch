#!/bin/bash
#SBATCH --job-name=prepare_sft
#SBATCH --account=cs-433
#SBATCH --qos=academic
#SBATCH --partition=academic
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00

set -euo pipefail

cd "$HOME/cs433-llm"
source .venv/bin/activate

export NANOCHAT_BASE_DIR=/scratch/$USER/cs433/nanochat
export PYTHONUNBUFFERED=1

python -m scripts.prepare_data \
    --config configs/data/sft_v1.json \
    --num-workers 8

echo "SFT data preparation completed."
