#!/bin/bash
# =============================================================================
# Post-training runs of the experiments: SFT (one or two stages) and optionally RL on existing base checkpoints, then the
# validation suite. First used by experiments/post-sft-scout.md; later for every SFT variant, the submitted model's
# included (experiments/RUNS.md). One variant per job, looped over BASES.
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
SKIP_SFT="${SKIP_SFT:-}"                                   # 1: RL from an existing sft:<base>-<VARIANT> (its -st2 with STAGE2_MIX);
                                                           # stage1: stage 2 from an existing sft:<base>-<VARIANT>
BASE_STEP="${BASE_STEP:-}"                                 # SFT from this base step (default: the last)
TAG_SUFFIX="${TAG_SUFFIX:-}"                               # output tags <base><TAG_SUFFIX>-<VARIANT>
SFT_ARGS="${SFT_ARGS:-}"                                   # extra chat_sft flags, e.g. "--prompt-loss-weight 0.3"
STAGE2_MIX="${STAGE2_MIX:-}"                               # second SFT stage on this mixture, from the first one (tag <out><ST2_SUFFIX>)
STAGE2_ARGS="${STAGE2_ARGS:---init-lr-frac 0.2 --batch-size 128}"
ST2_SUFFIX="${ST2_SUFFIX:--st2}"                            # stage-2 output tag <out><ST2_SUFFIX>
PROBE="${PROBE:-}"                                         # 1: scripts.probe after every stage (sampled and cross-format accuracy)
DATA_SEED="${DATA_SEED:-42}"                               # order of the SFT rows in both stages (NANOCHAT_SEED does not change it)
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
            --val-every=-1 --save-every=-1 --data-seed=$DATA_SEED $SFT_ARGS \
            --run=$WANDB_RUN
        python -m scripts.evaluate --model sft:$out --output results/$out.json --save-outputs results/$out.jsonl
        python -m scripts.dump_completions --model sft:$out --out results/$out.full.jsonl
        [ -z "$PROBE" ] || python -m scripts.probe --models sft:$out --out results/$out.probe.jsonl
    fi
    if [ -n "$STAGE2_MIX" ]; then
        st2=$out$ST2_SUFFIX
        if [ "$SKIP_SFT" != 1 ]; then
            python -m scripts.chat_sft --source=sft --model-tag=$out --output-tag=$st2 --mixture="$STAGE2_MIX" \
                --device-batch-size=32 --val-every=-1 --save-every=-1 --data-seed=$DATA_SEED $STAGE2_ARGS --run=$WANDB_RUN
            python -m scripts.evaluate --model sft:$st2 --output results/$st2.json --save-outputs results/$st2.jsonl
            python -m scripts.dump_completions --model sft:$st2 --out results/$st2.full.jsonl
            [ -z "$PROBE" ] || python -m scripts.probe --models sft:$st2 --out results/$st2.probe.jsonl
        fi
        out=$st2
    fi
    if [ -n "$do_rl" ]; then
        rl_out=$out$RL_SUFFIX
        python -m scripts.chat_rl --model-tag=$out --output-tag=$rl_out \
            --math-tokens=$RL_MATH_TOKENS --code-tokens=$RL_CODE_TOKENS --run=$WANDB_RUN
        python -m scripts.evaluate --model rl:$rl_out --output results/$rl_out-rl.json --save-outputs results/$rl_out-rl.jsonl
        python -m scripts.dump_completions --model rl:$rl_out --out results/$rl_out-rl.full.jsonl
        [ -z "$PROBE" ] || python -m scripts.probe --models rl:$rl_out --out results/$rl_out-rl.probe.jsonl
    fi
done
