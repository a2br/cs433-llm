#!/bin/bash
#SBATCH --job-name=prepare_sft
#SBATCH --account=cs-433
#SBATCH --qos=academic
#SBATCH --partition=academic
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00

# Submit from the repository root on Jed. Override NANOCHAT_BASE_DIR if needed.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
source "${VENV_DIR:-.venv}/bin/activate"
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-/scratch/$USER/nanochat}"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1

python -m scripts.prepare_data \
    --config "${DATA_CONFIG:-configs/data/sft_v1.json}" \
    --num-workers "${SLURM_CPUS_PER_TASK:-8}"

echo "SFT data preparation completed."
