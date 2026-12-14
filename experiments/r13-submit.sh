#!/bin/bash
# 2026-12-13: round 13 (experiments/r13-plain-schedule.md). Same remote command as r12-submit.sh.
# d14-3k: d14-mix's pretraining with a 3000-step schedule run to its end (V0's SFT as readout), then H4's SFT x2
# with RL 10M + 10M, which wait for the pretraining (afterok). DRY=1 prints the remote commands and submits nothing.
# Refused once d14-3k is in submissions.tsv.
set -euo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
SHA=f21a9e9ded
TSV=${TSV:-$REPO/kuma-results/submissions.tsv}
DRY=${DRY:-}
[ -n "$DRY" ] || ! cut -f5 "$TSV" | grep -qx d14-3k || { echo "d14-3k is already in $TSV" >&2; exit 1; }

submit() {  # submit <name> <after job id or -> <runner> VAR=VAL ...
    local name=$1 after=$2 runner=$3; shift 3
    local env_args="" v
    for v in "$@"; do env_args+=" $(printf '%q' "$v")"; done
    local sb="--parsable -J $(printf '%q' "$name") -o \$HOME/cs433-llm/logs/%x-%j.out"
    [ "$after" = - ] || sb+=" --dependency=afterok:$after"
    local remote="set -e; cd \$HOME/wt/$SHA; [ \"\$(git rev-parse --short=10 HEAD)\" = $SHA ]; env RUNNER=$(printf '%q' "$runner")$env_args sbatch $sb runs/kuma.sbatch"
    if [ -n "$DRY" ]; then echo "[$name] $remote" >&2; echo "DRY-$name"; return; fi
    local out job
    out=$(ssh -a kuma "$remote")
    job=$(echo "$out" | grep -E '^[0-9]+(;.*)?$' | tail -1 | cut -d';' -f1)
    [ -n "$job" ] || { echo "no job id for $name: $out" >&2; exit 1; }
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$(date +%Y-%m-%dT%H:%M:%S)" "$job" "$SHA" best-model "$name" "$runner" "$* (after $after)" >> "$TSV"
    echo "$job"
}

R=runs/sft_proxy.sh
COMMON=(DATA_CONFIG=configs/data/breadth.json WANDB_INIT_TIMEOUT=600 RL_MATH_TOKENS=1e7 RL_CODE_TOKENS=1e7 RL_SUFFIX=-r1
        "STAGE2_ARGS=--init-lr-frac 0.3 --batch-size 128 --unembedding-lr 0.008")
H4=(VARIANT=pyfirstmmb SFT_MIX=tinygsm_xl:2,magicoder:1,smoltalk_py:1,metamath_new:2,metamath_bwd:1
    STAGE2_MIX=gsm8k:3,gsm8k_short:2,mbpp:4,tinygsm_xl:0.05)
WD="SFT_ARGS=--weight-decay 0.053"   # the value H4 inherited at step 3000, as for d14-mix
M=(BASES=d14-3k BASE_STEP=3000)      # the last step

PT=(DATA_CONFIG=configs/data/best.json WANDB_INIT_TIMEOUT=600 TAG=d14-3k
    MIX=configs/mixtures/d14_web_math_code_33_33_33.json DEPTH=14 ITERS=3000 BATCH=512 SAVE_EVERY=1000)   # d14-mix's, ITERS=3759
pt=$(submit d14-3k - runs/pt_proxy.sh "${PT[@]}")
a=$(submit 3k-h4    "$pt" $R "${COMMON[@]}" "${M[@]}" "${H4[@]}" "$WD")
b=$(submit 3k-h4-r2 "$pt" $R "${COMMON[@]}" "${M[@]}" TAG_SUFFIX=-r2 NANOCHAT_SEED=1 "${H4[@]}" "$WD")
echo "d14-3k $pt | H4's SFT $a $b"
