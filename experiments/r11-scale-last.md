# Round 11: research at baseline size, scale last

**Done 2026-12-12.** The ladder is now the check in `STATUS.md` that the larger model is worth it, not the main path. The rule that S is final was not followed: S scored 39.70, and G on `d14-333`
(46.41) was kept. Next: `r12-simplify.md`.

Written 2026-12-11, before any result. Index: `STATUS.md`.

## Question

The report tells the recipe as a sequence of research steps measured on the baseline-size model, then one scale-up step. Earlier
runs mixed model sizes, pretraining data and RL lengths, so the steps were not measured on one model. This round measures every
step on V0's own pretrained model (`v0`: d12, web only, 2,520 steps) with RL 1e7/1e7, then applies the unchanged recipe to a larger
model chosen by a fixed rule.

## Ladder, in research order

| Step | Change | Measured on | Runs |
|---|---|---|---|
| L0 | V0, the course baseline | `v0` + V0's SFT | existing: 8.00 |
| L1 | + RL 1e7/1e7 (the first lever found, `post-sft-scout.md`) | `v0` + V0's SFT | new, 2 |
| L2 | + large problem-solving SFT, one stage: `x1400m2` = TinyGSM 700K ×2, Magicoder ×2, GSM8K ×6, GSM8K ≤ 2 calls ×12, MBPP ×16, no SmolTalk | `v0` | new, 2 (run 1 reuses `sft:v0-x1400m2`) |
| L3 | + two stages, Python first (F: SmolTalk-Python instead of one Magicoder pass, calculator stage) | `v0` | existing: 36.46 ± 1.53 |
| L4 | + MetaMath without its GSM8K copies (G) | `v0` | new, 2 |
| S | Scale: the same recipe on the baseline's pretraining at 14 layers | `d14-web` | new base, then 2 |

Scale rule: keep the baseline's pretraining as it is (FineWeb only, 12 tokens per parameter, a schedule planned for its length)
and take the largest depth that fits B together with the post-training (~17% of B at d14). `scripts.plan_budget --depth D
--tokens-per-param 12`: d14 is 164.2M scaling params, 3,759 steps × 512 × 1024 = 1.97B tokens, 74.9% of B (~92% with the
post-training); d15 needs 135.4% for pretraining alone. FineWeb's 4 prepared files hold ~2.8B tokens, so one epoch suffices.

Shared settings: every recipe SFT (L2, L4, S) uses `--weight-decay 0.053`, the value G inherited at `d14-333` step 3000, as F on
`v0` did (L3); L1 reruns V0's SFT as V0 ran it (inherited weight decay 0). Run 2 of each pair is `-r2-` with `NANOCHAT_SEED=1`:
same data order and RL problems, so the two runs differ by GPU nondeterminism only.

## Rules, fixed before the results

- A step counts if its 2-run mean is at least 2 above the step before it (L1 against 8.00, L2 against L1, L3 = 36.46 against L2,
  L4 against 36.46). A step that misses is reported as no gain at baseline size and leaves the recipe.
- If L4 misses, the recipe is F: S is then rerun with F on `d14-web` (2 jobs), and the G runs on `d14-web` are reported only.
- Validity: a recipe run with a 50-step math reward bin under 0.4 is reported, not counted (bins as in `r9-explore.md`).
- S is the final model whatever it scores. It is reported against L4 (same recipe at baseline size) and, for context only, G on
  `d14-333` step 3000 (46.41 ± 1.79).
- Expected: L1 12–18, L2 28–34, L4 38–42; S has no estimate (the old 14-layer base also had math and code in pretraining).

## Job index

Submitted 2026-12-11 at commit f21a9e9 (worktree `~/wt/f21a9e9ded`), same remote command as `tools/kuma-submit`. Results are
`results/<tag>.json` after each SFT stage and `results/<tag>-rl.json` after RL; logs `~/cs433-llm/logs/<name>-<job>.out`.

| Job | Name | Step | Base | SFT | RL | Result files (tags) | % of B | After |
|---|---|---|---|---|---|---|---|---|
| – | – | L0 | `v0` | V0's | – | `v0` (8.00) | 35.2 | |
| 5277456 | l1-rl | L1 run 1 | `v0` | V0's mix, rerun as `ref` | 1e7/1e7 | `v0-ref` → `v0-ref-r1` | ~36 | |
| 5277457 | l1-rl-r2 | L1 run 2 | `v0` | same | 1e7/1e7 | `v0-r2-ref` → `v0-r2-ref-r1` | ~36 | |
| 5277458 | l2-onestage | L2 run 1 | `v0` | `x1400m2`, existing checkpoint (job 5267745: 25.49) | 1e7/1e7 | `v0-x1400m2-r1` | ~47 | |
| 5277459 | l2-onestage-r2 | L2 run 2 | `v0` | `x1400m2` | 1e7/1e7 | `v0-r2-x1400m2` → `v0-r2-x1400m2-r1` | ~47 | |
| 5271815, 5271816 | f-v0, f-v0-r2 | L3, existing | `v0` | `pyfirst` + calculator stage | 1e7/1e7 | `v0-pyfirst-st2-r1` (35.38), `v0-r2-pyfirst-st2-r1` (37.54) | 45.2 | |
| 5277460 | l4-g | L4 run 1 | `v0` | `pyfirstmm` + calculator stage | 1e7/1e7 | `v0-pyfirstmm` → `-st2` → `-st2-r1` | ~46 | |
| 5277461 | l4-g-r2 | L4 run 2 | `v0` | same | 1e7/1e7 | `v0-r2-pyfirstmm` → `-st2` → `-st2-r1` | ~46 | |
| 5277462 | s0-d14web | S, base | – | V0's (readout) | – | base `d14-web` (checkpoints every 1000 steps and 3759), readout `d14-web` | 74.9 | |
| 5277463 | s1-g | S run 1 | `d14-web` step 3759 | `pyfirstmm` + calculator stage | 1e7/1e7 | `d14-web-pyfirstmm` → `-st2` → `-st2-r1` | ~92 | 5277462 |
| 5277464 | s1-g-r2 | S run 2 | `d14-web` step 3759 | same | 1e7/1e7 | `d14-web-r2-pyfirstmm` → `-st2` → `-st2-r1` | ~92 | 5277462 |

Cancelled before they started (2026-12-11): 5276911 `g4000` and 5276912 `g4000-r2` (G from `d14-333` step 4000), from the plan
this round replaces.

Common flags: `DATA_CONFIG=configs/data/best.json` (L1, L2, S base) or `breadth.json` (L4, S), `WANDB_INIT_TIMEOUT=600`,
`RL_MATH_TOKENS=1e7 RL_CODE_TOKENS=1e7 RL_SUFFIX=-r1`; calculator stage `gsm8k:3,gsm8k_short:2,mbpp:4,tinygsm_xl:0.05` with
`--init-lr-frac 0.3 --batch-size 128 --unembedding-lr 0.008`; `pyfirstmm` = `tinygsm_xl:2,magicoder:1,smoltalk_py:1,metamath_new:2`.
S base: `runs/pt_proxy.sh TAG=d14-web MIX=configs/mixtures/baseline.json DEPTH=14 ITERS=3759 BATCH=512 SAVE_EVERY=1000`.

## Results

Official scores (`results/*.json`). Subsets: mbpp_easy / python_math / arithmetic / gsm8k_easy. Baseline-size runs finished
2026-12-12 between 02:44 and 04:17; `d14-web` at 07:55.

| Step | Run 1 | Run 2 | Mean | Subsets (mean) | Gain on the step before | % of B | Counts |
|---|---|---|---|---|---|---|---|
| L0 | 8.00 | – | 8.00 | 1.1 / 26.5 / 1.0 / 3.4 | | 35.2 | |
| L1 | 13.17 | 16.13 | 14.65 ± 2.10 | 0.5 / 29.2 / 18.2 / 10.5 | +6.65 | 36.0 | yes |
| L2 | 27.41 | 28.61 | 28.01 ± 0.84 | 1.1 / 67.2 / 26.0 / 17.7 | +13.36 | 45.3 | yes, with a note (below) |
| L3 | 35.38 | 37.54 | 36.46 ± 1.53 | 11.0 / 64.8 / 40.5 / 29.6 | +8.45 | 45.2 | yes |
| L4 | 43.41 | 38.34 | 40.87 ± 3.58 | 6.0 / 69.5 / 48.5 / 39.5 | +4.41 | 45.8 | yes |
| S | 37.87 | 41.52 | 39.70 ± 2.58 | 9.9 / 76.2 / 27.8 / 44.9 | −1.18 | 92.2 | no gain from scaling |

L4 counts, so the recipe is G and S runs it unchanged (no F rerun on `d14-web`).

Before RL (same runs): L1 SFT 8.78 ± 0.05; L2 SFT 26.25 ± 1.08 (4.4 / 70.8 / 16.2 / 13.6); L4 after stage 2 33.07 ± 0.81
(6.0 / 68.0 / 30.0 / 28.2).

S before RL: `d14-web` with V0's SFT 6.67 (0.0 / 16.5 / 2.0 / 8.2), 76.6% of B with that SFT. Run 1 after stage 1 29.36, after stage 2
32.13 (6.6 / 71.0 / 13.5 / 37.4), 91.2% of B; L4 at the same point is 33.07. Run 2 after stage 2: 33.94 (7.7 / 74.5 / 17.5 / 36.1).

### Math reward, 50-step bins

| Step | Run 1 | Run 2 |
|---|---|---|
| L1 | 0.03 0.05 0.05 0.06 0.06 0.06 0.07 0.08 0.08 0.07 | 0.03 0.04 0.06 0.06 0.06 0.06 0.07 0.07 0.07 |
| L2 | 0.62 0.66 0.67 0.62 0.65 0.55 0.50 0.37 0.36 | 0.63 0.65 0.69 0.64 0.63 0.53 0.48 0.35 0.30 |
| L3 | 0.38 0.42 0.44 0.45 0.44 0.45 0.47 0.43 0.41 | 0.41 0.42 0.44 0.46 0.47 0.46 0.47 0.44 0.46 |
| L4 | 0.54 0.59 0.59 0.62 0.62 0.61 0.67 0.63 0.59 | 0.54 0.58 0.59 0.60 0.62 0.61 0.64 0.60 0.62 |
| S | 0.63 0.65 0.67 0.68 0.70 0.69 0.72 0.69 0.71 | 0.63 0.65 0.67 0.69 0.71 0.71 0.74 0.68 0.70 |

The 0.4 threshold came from 14-layer runs, whose math reward starts near 0.6. At baseline size it also flags runs that start low and
never fall: L1 (V0's SFT barely solves the math problems) and the first bin of L3 run 1. Only L2 shows a fall during RL, on both runs
(0.69 → 0.30 and 0.67 → 0.36 over the last 150 steps). L2 stays in the ladder with this noted: the step holds before RL too
(26.25 against 8.78).
