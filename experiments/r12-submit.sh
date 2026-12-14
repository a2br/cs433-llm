#!/bin/bash
# 2026-12-12: round 12 (experiments/r12-simplify.md). Same remote command as tools/kuma-submit.
# PART=2 SFT=<hmin|hlite|h4>: the two runs on d14-mix, once it has finished. DRY=1 prints the remote commands and submits nothing.
# PART=1 (d14-mix, glite, gmin, gcopies) was submitted on 2026-12-12; PART=h (hlite and hmin, replacing glite and gmin) the same day.
# Both are refused unless DRY=1 (PART=h: unless SUBMIT_H=1).
set -euo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
SHA=f21a9e9ded
TSV=${TSV:-$REPO/kuma-results/submissions.tsv}
DRY=${DRY:-}; PART=${PART:?PART=2 (PART=1 and PART=h are already submitted)}
[ "$PART" = 2 ] || [ -n "$DRY" ] || { [ "$PART" = h ] && [ -n "${SUBMIT_H:-}" ]; } || { echo "PART=$PART was submitted on 2026-12-12" >&2; exit 1; }

submit() {  # submit <name> <runner> VAR=VAL ...
    local name=$1 runner=$2; shift 2
    local env_args="" v
    for v in "$@"; do env_args+=" $(printf '%q' "$v")"; done
    local sb="--parsable -J $(printf '%q' "$name") -o \$HOME/cs433-llm/logs/%x-%j.out"
    local remote="set -e; cd \$HOME/wt/$SHA; [ \"\$(git rev-parse --short=10 HEAD)\" = $SHA ]; env RUNNER=$(printf '%q' "$runner")$env_args sbatch $sb runs/kuma.sbatch"
    if [ -n "$DRY" ]; then echo "[$name] $remote" >&2; echo "DRY-$name"; return; fi
    local out job
    out=$(ssh -a kuma "$remote")
    job=$(echo "$out" | grep -E '^[0-9]+(;.*)?$' | tail -1 | cut -d';' -f1)
    [ -n "$job" ] || { echo "no job id for $name: $out" >&2; exit 1; }
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$(date +%Y-%m-%dT%H:%M:%S)" "$job" "$SHA" best-model "$name" "$runner" "$*" >> "$TSV"
    echo "$job"
}

R=runs/sft_proxy.sh
COMMON=(DATA_CONFIG=configs/data/breadth.json WANDB_INIT_TIMEOUT=600 RL_MATH_TOKENS=1e7 RL_CODE_TOKENS=1e7 RL_SUFFIX=-r1
        "STAGE2_ARGS=--init-lr-frac 0.3 --batch-size 128 --unembedding-lr 0.008")
G2=STAGE2_MIX=gsm8k:3,gsm8k_short:2,mbpp:4,tinygsm_xl:0.05
S2=STAGE2_MIX=gsm8k:5,mbpp:4
GLITE=SFT_MIX=tinygsm_xl:2,magicoder:1,metamath_new:2
GMIN=SFT_MIX=tinygsm_xl:2,metamath_new:2
GCOP=SFT_MIX=tinygsm_xl:2,magicoder:1,smoltalk_py:1,metamath_fwd:1
HLITE=SFT_MIX=tinygsm_xl:2,magicoder:1,metamath_new:2,metamath_bwd:1
HMIN=SFT_MIX=tinygsm_xl:2,metamath_new:2,metamath_bwd:1
H4=SFT_MIX=tinygsm_xl:2,magicoder:1,smoltalk_py:1,metamath_new:2,metamath_bwd:1
A=(BASES=d14-333 BASE_STEP=3000 TAG_SUFFIX=-s3000)
B=(BASES=d14-333 BASE_STEP=3000 TAG_SUFFIX=-s3000-r2 NANOCHAT_SEED=1)

if [ "$PART" = 1 ]; then
    mix=$(submit d14-mix runs/pt_proxy.sh DATA_CONFIG=configs/data/best.json WANDB_INIT_TIMEOUT=600 TAG=d14-mix MIX=configs/mixtures/d14_web_math_code_33_33_33.json DEPTH=14 ITERS=3759 BATCH=512 SAVE_EVERY=1000)
    l1=$(submit glite      $R "${COMMON[@]}" "${A[@]}" VARIANT=glite   $GLITE $S2)
    l2=$(submit glite-r2   $R "${COMMON[@]}" "${B[@]}" VARIANT=glite   $GLITE $S2)
    m1=$(submit gmin       $R "${COMMON[@]}" "${A[@]}" VARIANT=gmin    $GMIN  $S2)
    m2=$(submit gmin-r2    $R "${COMMON[@]}" "${B[@]}" VARIANT=gmin    $GMIN  $S2)
    c1=$(submit gcopies    $R "${COMMON[@]}" "${A[@]}" VARIANT=gcopies $GCOP  $G2)
    c2=$(submit gcopies-r2 $R "${COMMON[@]}" "${B[@]}" VARIANT=gcopies $GCOP  $G2)
    echo "mix $mix | glite $l1 $l2 | gmin $m1 $m2 | gcopies $c1 $c2"
elif [ "$PART" = h ]; then
    l1=$(submit hlite      $R "${COMMON[@]}" "${A[@]}" VARIANT=hlite $HLITE $S2)
    l2=$(submit hlite-r2   $R "${COMMON[@]}" "${B[@]}" VARIANT=hlite $HLITE $S2)
    m1=$(submit hmin       $R "${COMMON[@]}" "${A[@]}" VARIANT=hmin  $HMIN  $S2)
    m2=$(submit hmin-r2    $R "${COMMON[@]}" "${B[@]}" VARIANT=hmin  $HMIN  $S2)
    echo "hlite $l1 $l2 | hmin $m1 $m2"
elif [ "$PART" = 2 ]; then
    case "${SFT:?}" in
        hmin)  V=(VARIANT=hmin $HMIN $S2) ;;
        hlite) V=(VARIANT=hlite $HLITE $S2) ;;
        h4)    V=(VARIANT=pyfirstmmb $H4 $G2) ;;
        *)     echo "unknown SFT=$SFT" >&2; exit 1 ;;
    esac
    WD="SFT_ARGS=--weight-decay 0.053"
    M=(BASES=d14-mix BASE_STEP=3759)   # the last step: fails if pretraining has not finished, instead of starting from an earlier save
    a=$(submit mix-$SFT    $R "${COMMON[@]}" "${M[@]}" "${V[@]}" "$WD")
    b=$(submit mix-$SFT-r2 $R "${COMMON[@]}" "${M[@]}" TAG_SUFFIX=-r2 NANOCHAT_SEED=1 "${V[@]}" "$WD")
    echo "d14-mix + $SFT: $a $b"
else
    echo "unknown PART=$PART" >&2; exit 1
fi
