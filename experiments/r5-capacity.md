# Round 5: where the logic failures come from

**History.** Superseded: the current model and next steps are in `STATUS.md`. Kept from this round: the large TinyGSM SFT.

Submitted 2026-12-02. Index and current best: `STATUS.md`.

The best model (28.47) fails on choosing operations (gsm8k_easy plan ~58%, python_math wrong operation ~40%) and on
algorithms (mbpp_easy). The size is pinned by B (d14 is compute-optimal), so two questions: does the model see too little
problem-solving data (H1), and is its shape wrong (H2)?

## H1: large SFT instead of the last 14% of pretraining

D showed that the step-4000 base (79.7% of B) is as good after SFT as the final one (24.32 vs 22.16 / 24.01).
Post-training data may only be used in SFT, but SFT can be as large as we like, at the same cost per token.
TinyGSM's first shard has ~700K problems (we used 100K); its problems are GSM8K-style, in the python_math format.

All arms: base `d14-333` step 4000, SFT `gsm8k:6,gsm8k_short:12,mbpp:16` + the TinyGSM/Magicoder below, then RL 3e7 + 3e7.

| Arm | TinyGSM | Magicoder | Expected % of B |
|---|---|---|---|
| `ncsh` (D's SFT) | 100K (`tinygsm_l:1`) | ×1 | ~85 |
| `x350` | 350K (`tinygsm_xl:0.5`) | ×1 | ~88 |
| `x700` | 700K (`tinygsm_xl:1`) | ×1 | ~91 |
| `x700m2` | 700K | ×2 | ~92 |

Read: python_math wrong-operation share (direct), gsm8k_easy plan share (transfer from Python to calculator solutions),
mbpp_easy (Magicoder ×2). A trend 100K → 350K → 700K is the evidence; single arms are within SFT noise (±2).

## H2: model shape at equal FLOPs (d8 scale)

Same data and steps budget as P1-d (2.53e17 FLOPs, `p1_web_math_code_33_33_33.json`), `ncsh` readout SFT, no RL, 3 seeds.

| Shape | Width | Heads × dim | Scaling params | FLOPs/token | Steps × 256 × 1024 |
|---|---|---|---|---|---|
| d8 (reference: P1-d bases + `c1` readout, 14.71 ± 1.38) | 512 | 4 × 128 | 41.9M | 3.02e8 | 3200 |
| d16 (`sh16`) | 384 | 6 × 64 | 40.9M | 3.21e8 | 3010 |
| d12 (`sh12`) | 448 | 7 × 64 | 43.6M | 3.28e8 | 2946 |

Caveat: head dim 64 vs 128 changes with the shape.

## H3: more RL for stopping

D (5171542): step-4000 base, `ncsh` SFT, RL 9e7 + 9e7. **Failed at RL step 2200** (4 h 57): the step-2200 checkpoint
could not be written (transient /scratch error; writes work again). Step 2100 = 5.0e7 + 5.0e7 RL tokens is intact and is
scored instead (job 5177867, `runs/dump.sh`, `results/rl_d14-333-s4000-ncsh_2100.full.jsonl`). `D-r3` runs RL 3e7 + 3e7 on the same SFT, so H3 is read
from one SFT checkpoint, and `D-r3` is also H1's 100K arm.

## Jobs

| Job | Name | Setup |
|---|---|---|
| 5176023 | prep-r5 | builds `tinygsm_xl` (done, 7 min) |
| 5176065 | x700 | H1, TinyGSM 700K |
| 5176102 / 5176104 / 5176113 | sh16, sh16-s1, sh16-s2 | H2, d16 × 384 |
| 5176103 / 5176105 / 5176114 | sh12, sh12-s1, sh12-s2 | H2, d12 × 448 |
| ~~5176036 / 5176116 / 5177020~~ | D-r3, x350, x700m2 | failed ~15:40: checkpoint writes refused on /scratch (`No space left on device` / `cannot be opened`, same event as D); x700m2: wandb timeout |
| 5178127 | D-r3 | resubmitted |
| 5178128 | x350 | resubmitted |
| 5178129 | x700m2 | resubmitted |
| 5178130 | x700-r2 | H1 noise: x700 again with `NANOCHAT_SEED=1` (tag `d14-333-s4000-r2-x700`) |
| 5178131 | D-f9 | H3: D's RL 9e7 + 9e7 rerun from `sft:d14-333-s4000-ncsh` (tag `-f9`), checkpoints every 100 steps |
| 5178399 | d20-333 | H2 at d14 budget: d20 × 768 (12 × 64 heads), 4470 × 512 × 1024 (same FLOPs as d14), saves every 500, `ncsh` readout |
| 5178132 | D-curve | scores D's RL checkpoints 300–1800 (step 2100: 28.19): where calculator use on arithmetic collapses |

Resubmissions (5178127–32) run at commit c962eb9 (same code) with `WANDB_MODE=offline`, submitted with `sbatch` from the
Kuma worktree because Kuma could not reach GitHub.

All at commit dbaa130, after prep-r5. Outputs: `results/d14-333-s4000-<arm>[-rl].json`, `results/sh1{2,6}[-s1|-s2].json` (+ `.full.jsonl`).

## Results

### D at RL step 2100 (5.0e7 + 5.0e7 RL tokens, 87.1% of B; mid-schedule, RL LR not decayed)

| Model | Score | mbpp | py | arith | gsm8k | % of B |
|---|---|---|---|---|---|---|
| `s4000-ncsh` SFT | 24.32 | 5.5 | 51.0 | 26.5 | 14.3 | ~84 |
| `s4000-ncsh` + RL 5e7/5e7 (step 2100) | 28.19 | 9.9 | 52.0 | 32.5 | 18.4 | 87.1 |
| best (`ncsh` + RL 3e7/3e7, full base) | 28.47 ± 0.52 | 8.8 | 54.5 | 29.5 | 21.1 | 98.5 |

Arithmetic stages (%): correct 32, tool decision 26, invented 12, syntax 1, copying 2, **stopping 17** (best: 42 / 60), plan 10.
gsm8k_easy: plan 60 (unchanged).

- Same score as the best with 11% less of B. Arithmetic is the best so far (32.5%).
- More RL cuts stopping (40 → 17%), but answers without a calculator call rise (8 → 26%). Compare with D-r3 (same SFT, 3e7).

### H2 results: shape at d8 FLOPs (3 seeds each, `ncsh` SFT readout, no RL)

| Shape | Score | Per seed (42 / 1 / 2) | mbpp | py | arith | gsm8k |
|---|---|---|---|---|---|---|
| d8 × 512 (`c1` on P1-d) | 14.71 ± 1.38 | 14.23 / 16.26 / 13.64 | 1.8 | 35.0 | 13.8 | 8.2 |
| **d12 × 448** | **16.98 ± 1.43** | 17.34 / 18.20 / 15.41 | 1.1 | 38.7 | **20.0** | 8.2 |
| d16 × 384 | 15.39 ± 1.68 | 13.45 / 16.31 / 16.42 | 0.7 | 40.0 | 15.2 | 5.7 |

Paired by seed: d12 − d8 = +3.11 / +1.94 / +1.77 (mean +2.27, sd 0.74); d16 − d8 = −0.78 / +0.05 / +2.78 (noise).
Arithmetic stages (d12 / d16): correct 20 / 15, tool 17 / 16, invented 14 / 14, stopping 42 / 47. gsm8k plan 68 / 64.

- **H2 supported for moderate depth**: 1.5× deeper and 0.875× wider wins in every seed, mostly on arithmetic (+6) and python_math (+4).
  Twice as deep and 0.75× wider gains nothing. Head dim 64 vs 128 is confounded.
- Neither shape changes gsm8k planning (64–68%) or mbpp (≤ 2% at d8).
- Next: d20 × 768 at the d14 budget (5178399), the same ratio as d12/d8.


### H1 results: large SFT on the step-4000 base (RL 3e7 + 3e7 unless noted)

Scores here come from completion dumps; official scores: `r7-plan.md`, last section.

| Arm | SFT | + RL | mbpp | py | arith | gsm8k | % of B |
|---|---|---|---|---|---|---|---|
| `ncsh` (100K), D-r3 | 24.32 | 24.27 | 3.3 | 56.0 | 23.5 | 14.3 | ~86 |
| `x350` | 25.29 | 29.00 | 7.7 | 65.0 | 19.5 | 23.8 | 87.5 |
| `x700` (seeds 42 / 1) | 27.28 / 26.30 | 35.51 / 34.45 | 5.5 / 2.2 | 65.0 / 64.0 | 45.0 / 41.0 | 26.5 / 30.6 | 90.7 |
| **`x700m2`** | 30.47 | **39.00** | 12.1 | 70.5 | 43.5 | 29.9 | 91.7 |

Arithmetic stages (x700 / x700m2): correct 45 / 44, stopping 24 / 21 (100K: 44). gsm8k plan 52 / 42 (100K: 56).
mbpp failures (x700m2): pass 11, wrong answer 44, crash 32 (TypeError 14). x700 seed 1: 74 SyntaxErrors on mbpp (format collapse, one seed).

- **H1 supported**: 100K → 350K → 700K TinyGSM, +5 then +6 after RL; Magicoder ×2 adds +3.5 (one seed).
  The gain shows up after RL: RL roughly doubles arithmetic (15 → 45) once the SFT is large. Stopping drops to ~22%.
- gsm8k plan errors move for the first time (56 → 42–52%).
- D-r3 (100K, 3e7) at 24.27 vs the best's 28.47 and D step 600 at 28.21: RL from the same SFT is ±3 per run.

### D curve (RL 9e7 + 9e7 schedule, `ncsh` SFT)

| Step | 300 | 600 | 900 | 1200 | 1500 | 1800 | 2100 |
|---|---|---|---|---|---|---|---|
| Score | 19.30 | 28.21 | 27.06 | 24.54 | 27.29 | 27.39 | 28.19 |
| arith | 22.5 | 40.0 | 26.0 | 24.5 | 31.5 | 30.5 | 32.5 |

No trend after step 600: H4 is not supported at this noise level. Checkpoint picking on val would be selecting noise.

### Failed again (2026-12-02 ~20:45, checkpoint writes refused on /scratch)

D-f9 (5178131) at RL step 1900 (checkpoints up to 1800 kept); d20-333 (5178399) at step 2500 (checkpoints 500–2000 kept).
`/scratch/debierre/nanochat` is 387G.

## Round 6 (submitted 2026-12-03, commit c962eb9)

| Job | Name | Setup | Reads |
|---|---|---|---|
| 5186228 | x700m2-r2 | x700m2 again, `NANOCHAT_SEED=1` (tag `d14-333-s4000-r2-x700m2`) | is 39.00 real |
| 5186229 | x700m3 | 700K TinyGSM, Magicoder ×3 | more code SFT for mbpp |
| 5186230 | d20-333-res | d20 pretraining resumed from step 2000 to 4470, saves every 1000, `ncsh` readout | d20 vs d14 base |
| 5186231 | d20-x700m2 | after 5186230: x700m2 SFT + RL 3e7/3e7 on d20 step 4000 (~83% of B pretraining, ~95% total) | H1 + H2 together |

### Round 6 results

Scores here come from completion dumps; official scores: `r7-plan.md`, last section.

| Model | SFT | + RL | mbpp | py | arith | gsm8k | % of B |
|---|---|---|---|---|---|---|---|
| d14 s4000 `x700m2` (seeds 42 / 1) | 30.47 / 27.74 | 39.00 / 35.64 (**37.32 ± 2.38**) | 12.1 / 9.9 | 70.5 / 70.0 | 43.5 / 37.5 | 29.9 / 25.2 | 91.7 |
| d14 s4000 `x700m3` | 27.28 | 37.24 | 8.8 | 74.5 | 40.5 | 25.2 | 92.7 |
| **d20 s4000 `x700m2`** | 31.95 | **39.55** | 11.0 | 77.0 | 50.5 | 19.7 | 95.6 |

d20 full base, `ncsh` readout: 25.80 (6.6 / 58.5 / 24.5 / 13.6) vs d14's 22.16 / 24.01, so the d20 base is ~+2.7 at equal FLOPs.

Arithmetic stages (d14 seed 1 / ×3 / d20): correct 38 / 40 / 50, stopping 30 / 20 / 16. gsm8k plan 49 / 49 / 60.
mbpp (d20): pass 10, wrong answer 33, crash 44 (SyntaxError 20).

- `x700m2` on d14 is 37.3 ± 2.4 over 2 seeds; 39.00 was the lucky seed. Magicoder ×3 adds nothing.
- d20 is ahead after SFT (+3.0 over the d14 mean) and after RL (+2.2), single seed: within RL noise. It gains on
  python_math and arithmetic, loses on gsm8k (plan 60%).
