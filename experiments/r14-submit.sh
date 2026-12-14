#!/bin/bash
# 2026-12-13: round 14 (experiments/r14-stage-order.md). Same remote command as r13-submit.sh.
# H4 with its two SFT stages in the reverse order: the calculator mix first (stage 2's settings), then the Python mix
# (stage 1's settings), on the shared pretrained model, RL 10M + 10M, two runs. DRY=1 prints the remote commands and
# submits nothing. Refused once rev-h4 is in submissions.tsv.
set -euo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
SHA=f21a9e9ded
TSV=${TSV:-$REPO/kuma-results/submissions.tsv}
DRY=${DRY:-}
[ -n "$DRY" ] || ! cut -f5 "$TSV" | grep -qx rev-h4 || { echo "rev-h4 is already in $TSV" >&2; exit 1; }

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
# H4 (h4-mmb, h4-mmb-r2): stage 1 = Python mix, LR frac 0.8, batch 512; stage 2 = calculator mix, LR frac 0.3, batch 128.
# Both stages: unembedding LR 0.008, Muon weight decay 0.053 (inherited from the step-3000 optimizer state). Swapped here.
COMMON=(DATA_CONFIG=configs/data/breadth.json WANDB_INIT_TIMEOUT=600 RL_MATH_TOKENS=1e7 RL_CODE_TOKENS=1e7 RL_SUFFIX=-r1 PROBE=1
        BASES=d14-333 BASE_STEP=3000)
REV=(VARIANT=calcfirst
     SFT_MIX=gsm8k:3,gsm8k_short:2,mbpp:4,tinygsm_xl:0.05 SFT_LR_FRAC=0.3 SFT_BATCH=128
     STAGE2_MIX=tinygsm_xl:2,magicoder:1,smoltalk_py:1,metamath_new:2,metamath_bwd:1
     "STAGE2_ARGS=--init-lr-frac 0.8 --batch-size 512 --unembedding-lr 0.008")
a=$(submit rev-h4    - $R "${COMMON[@]}" TAG_SUFFIX=-s3000 "${REV[@]}")
b=$(submit rev-h4-r2 - $R "${COMMON[@]}" TAG_SUFFIX=-s3000-r2 NANOCHAT_SEED=1 "${REV[@]}")
echo "reversed order: $a $b"
