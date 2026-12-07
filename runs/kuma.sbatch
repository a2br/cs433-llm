#!/bin/bash
# =============================================================================
# Slurm wrapper for EPFL Kuma (SCITAS): runs one experiment runner on one L40S.
#
#   tools/kuma-submit [VAR=VAL ...]                      # from your laptop (recommended, see KUMA.md)
#   mkdir -p logs && sbatch runs/kuma.sbatch              # by hand, from a checkout on Kuma
#   RUNNER=runs/experiment.sh TAG=v1 sbatch runs/kuma.sbatch
#
# Environment it reads (sbatch passes your environment through):
#   RUNNER       the runner to execute (default runs/baseline.sh)
#   WANDB_RUN    wandb run name (default <TAG>-<jobid> if wandb is logged in, else dummy = no logging)
#   WANDB_ENTITY the shared wandb team, so everyone sees the run
#   RESULTS_DIR  where results/*.json and the job status are copied (default ~/cs433-llm/results/<jobid>)
#   TEAM_DIR     optional shared folder (e.g. /work/cs-433/<team>): results are copied there too
#   + whatever the runner reads (TAG, SFT_TAG, SKIP_PRETRAIN, ...)
# =============================================================================
#SBATCH -J nanochat
#SBATCH -p l40s
#SBATCH --account=cs-433
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=46G             # max 5.9 GB per CPU on l40s; 8 CPUs + 46 GB = one GPU's share of a node
#SBATCH --time=08:00:00
#SBATCH -o logs/%x-%j.out

set -uo pipefail
umask 002   # files stay group-writable (shared /work folders)
cd "$SLURM_SUBMIT_DIR"
# uv is only in /usr/local/bin on the login node; on compute nodes it lives in ~/.local/bin,
# which a job submitted over a non-interactive ssh does not have on its PATH
export PATH="$HOME/.local/bin:$PATH"

export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-/scratch/$USER/nanochat}"
RUNNER="${RUNNER:-runs/baseline.sh}"
RESULTS_DIR="${RESULTS_DIR:-$HOME/cs433-llm/results/$SLURM_JOB_ID}"
mkdir -p "$NANOCHAT_BASE_DIR" "$RESULTS_DIR" results

# wandb: log by default when this account is logged in, so runs never go missing silently
if [ -z "${WANDB_RUN:-}" ]; then
    if [ -n "${WANDB_API_KEY:-}" ] || grep -Eqs "machine [^ ]*(wandb|coreweave)" ~/.netrc; then   # wandb now logs in to api.forge.coreweave.com
        export WANDB_RUN="${TAG:-run}-$SLURM_JOB_ID"
    else
        export WANDB_RUN=dummy
        echo "WARNING: wandb is not logged in on Kuma; this run is not logged (run: .venv/bin/wandb login)"
    fi
fi

START_MARKER="$(mktemp)"
echo "job      $SLURM_JOB_ID ($SLURM_JOB_NAME) on $(hostname), $(date -Is)"
echo "commit   $(git rev-parse HEAD 2>/dev/null || echo unknown) $(git diff --quiet 2>/dev/null || echo '(dirty)')"
echo "runner   $RUNNER"
echo "env      TAG=${TAG:-} SFT_TAG=${SFT_TAG:-} SKIP_PRETRAIN=${SKIP_PRETRAIN:-} WANDB_RUN=$WANDB_RUN WANDB_ENTITY=${WANDB_ENTITY:-} NANOCHAT_SEED=${NANOCHAT_SEED:-}"
echo "base dir $NANOCHAT_BASE_DIR"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
echo "============================================================"

# On any exit (success, crash, timeout, scancel): copy new results and write a status line
finish() {
    local code=$?
    find results -maxdepth 1 -name '*.json' -newer "$START_MARKER" -exec cp {} "$RESULTS_DIR"/ \; 2>/dev/null
    printf 'job=%s exit=%s end=%s commit=%s runner=%s tag=%s sft_tag=%s wandb=%s\n' \
        "$SLURM_JOB_ID" "$code" "$(date -Is)" "$(git rev-parse --short HEAD 2>/dev/null)" "$RUNNER" \
        "${TAG:-}" "${SFT_TAG:-}" "$WANDB_RUN" > "$RESULTS_DIR/status"
    if [ -n "${TEAM_DIR:-}" ]; then
        mkdir -p "$TEAM_DIR/results/$SLURM_JOB_ID" && cp -r "$RESULTS_DIR"/. "$TEAM_DIR/results/$SLURM_JOB_ID"/
    fi
    rm -f "$START_MARKER"
    echo "============================================================"
    echo "finished with exit code $code at $(date -Is); results in $RESULTS_DIR"
}
trap finish EXIT
trap 'echo "received SIGTERM (time limit or scancel)"; exit 143' TERM

# jobs of one commit share a worktree: create its Python environment under a lock, or jobs that start together collide
flock .venv.lock bash -c '[ -d .venv ] || uv venv; uv sync --extra gpu' || echo "WARNING: environment setup failed, the runner will retry"

# run in the background and wait, so the TERM trap fires right away instead of after the runner exits
bash "$RUNNER" &
wait $!
exit $?
