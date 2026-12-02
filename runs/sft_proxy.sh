#!/bin/bash
# =============================================================================
# SFT-only proxy: SFT (and optionally RL) on existing base checkpoints, then the validation suite.
# Used by experiments/post-sft-scout.md. One variant per job, looped over BASES (paired seeds).
#
#   tools/kuma-submit --runner runs/sft_proxy.sh --time 01:00:00 VARIANT=ref SFT_MIX=gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1
#
# Output tags: <base>-<VARIANT> (sft, rl), results/<base>-<VARIANT>[-rl].json
# =============================================================================
set -e
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat}"
WANDB_RUN="${WANDB_RUN:-dummy}"
VARIANT="${VARIANT:?set VARIANT}"
BASES="${BASES:-p1d-333 p1d-333-s1 p1d-333-s2}"          # base tags (P1-d, seeds 42/1/2)
SFT_MIX="${SFT_MIX:-gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1}"  # source:epochs
SFT_LR_FRAC="${SFT_LR_FRAC:-0.8}"                          # --init-lr-frac
SFT_BATCH="${SFT_BATCH:-512}"
DATA_CONFIG="${DATA_CONFIG:-configs/data/post_sft.json}"
RL_MATH_TOKENS="${RL_MATH_TOKENS:-0}"                      # >0 or RL_CODE_TOKENS>0: chat_rl after SFT
RL_CODE_TOKENS="${RL_CODE_TOKENS:-0}"
SKIP_SFT="${SKIP_SFT:-}"                                   # 1: RL from an existing sft:<base>-<VARIANT>
BASE_STEP="${BASE_STEP:-}"                                 # SFT from this base step (default: the last)
TAG_SUFFIX="${TAG_SUFFIX:-}"                               # output tags <base><TAG_SUFFIX>-<VARIANT>
RL_SUFFIX="${RL_SUFFIX:-}"                                 # RL output tag <base>-<VARIANT><RL_SUFFIX> (several RL runs per SFT)

command -v uv &> /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
[ -d ".venv" ] || uv venv
uv sync --extra gpu
source .venv/bin/activate

python -m scripts.prepare_data --config "$DATA_CONFIG"     # no-op once built (run it in a prep job first)
do_rl=""
if [ "$RL_MATH_TOKENS" != 0 ] || [ "$RL_CODE_TOKENS" != 0 ]; then do_rl=1; python -m scripts.prepare_data --rl; fi

for base in $BASES; do
    out="$base$TAG_SUFFIX-$VARIANT"
    if [ -z "$SKIP_SFT" ]; then
        python -m scripts.chat_sft \
            --model-tag=$base --output-tag=$out ${BASE_STEP:+--model-step=$BASE_STEP} \
            --mixture="$SFT_MIX" --init-lr-frac=$SFT_LR_FRAC \
            --batch-size=$SFT_BATCH --device-batch-size=32 \
            --val-every=-1 --save-every=-1 \
            --run=$WANDB_RUN
        python -m scripts.evaluate --model sft:$out --output results/$out.json --save-outputs results/$out.jsonl
        python -m scripts.dump_completions --model sft:$out --out results/$out.full.jsonl
    fi
    if [ -n "$do_rl" ]; then
        rl_out=$out$RL_SUFFIX
        python -m scripts.chat_rl --model-tag=$out --output-tag=$rl_out \
            --math-tokens=$RL_MATH_TOKENS --code-tokens=$RL_CODE_TOKENS --run=$WANDB_RUN
        python -m scripts.evaluate --model rl:$rl_out --output results/$rl_out-rl.json --save-outputs results/$rl_out-rl.jsonl
        python -m scripts.dump_completions --model rl:$rl_out --out results/$rl_out-rl.full.jsonl
    fi
done
