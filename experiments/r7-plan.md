# Round 7: best recipe, its errors, candidates

Written 2026-12-05. Index: `STATUS.md`.

## The best recipe, setting by setting

d14 x700m2 + RL: 37.32 ± 2.38 (2 seeds), 11.0 / 70.3 / 40.5 / 27.6, 91.7% of B. Same on d20: 39.55 (1 seed), 95.6%.

| Stage | Setting | Value | Baseline (V0) | Evidence |
|---|---|---|---|---|
| Pretraining | model | d14: 14 layers, width 896, 7 heads × 128, ctx 1024, full attention | d12, width 768 | compute-optimal for B (164M scaling params) |
| | alternative shape | d20 × 768, 12 heads × 64, same FLOPs | | R5 H2: +2.3 at d8, +2.7 readout at d14 |
| | data | ⅓ FineWeb (4 shards) / ⅓ FineMath (8) / ⅓ CodeParrot (10) | FineWeb only | P1: 5.35 → 9.39 at d8 |
| | length | 4666 steps × 512 × 1024 (2.45B tokens); **step 4000 used** (2.10B, 79.7% of B) | 1.32B tokens | D: s4000 as good after SFT |
| | optimizer | Muon 0.02, emb 0.3, unemb 0.008, wd 0.28, warmup 40, warmdown 65% to 5% | same | not tuned; step 4000 is mid-warmdown (LR ≈ 26%) |
| SFT | mixture | GSM8K ×6, GSM8K ≤ 2 calls ×12, MBPP ×16, TinyGSM 700K ×1, Magicoder ×2 (834K rows) | GSM8K ×4, MBPP ×8, TinyGSM 21K, SmolTalk | R4: no SmolTalk; R5: TinyGSM 100K → 700K +11 |
| | schedule | one pass, 524K tokens/step (~435 steps, 36 min), LR 0.8 × pretraining, warmdown 50% to 0, pretraining optimizer state | same | not tuned |
| RL | tokens | 3e7 math (GSM8K) + 3e7 code (TinyGSM 50K + MBPP), 1325 steps | none | R3: RL +6; B: less code RL ✗ |
| | fixed by rules | 16 samples × 16 problems, T = 1, 256 tokens, LR 0.01 × with linear decay, no KL | | |
| Inference | fixed | greedy, 512 tokens, calculator | | |

## Errors (d14 x700m2 seeds 42 / 1, d20 x700m2)

Problems solved by 0 / 1 / 2 / 3 of the three models:

| Subset | 0 | 1 | 2 | 3 | Read |
|---|---|---|---|---|---|
| mbpp_easy (91) | 74 | 7 | 7 | 3 | out of reach: wrong algorithm (~45%), crash (~35%) |
| python_math (200) | 23 | 29 | 38 | 110 | mostly solved; one systematic failure (below) |
| arithmetic (200) | 52 | 66 | 49 | 33 | **74% solved by some model, 16% by all**: unreliable, not unable |
| gsm8k_easy (147) | 77 | 39 | 22 | 9 | plan (42–60% of the subset) |

1. **RL corrupts the calculator format.** Answers with a doubled `<|python_start|>` (arithmetic / gsm8k):
   0% after SFT in all three; d14 RL 8% / 4–7%; **d20 RL 42% / 33%**, and 26% / 22% run to the 512-token limit
   (RL rollouts stop at 256, so these loops are never penalized). 60 of d20's ~99 arithmetic failures have it.
   Garbled text around correct calls ("28 dollars left… 28−1 = 27"). d20 still wins on python_math (+7).
2. **Inverse python_math questions** ("had some… took 87… now has 96… originally?"): 46 of 200, accuracy 39–50%
   vs 77–85% on the rest, ~25 of the ~55 failures. The model subtracts. Only 1.4% of TinyGSM's 679K problems
   match these phrasings (9.8K), against 23% of python_math.
3. **gsm8k**: missing steps (drops a given amount) and wrong operations; not tied to a format problem.

## Candidates

| # | Run | Fixes | Cost | % of B |
|---|---|---|---|---|
| 1 | Score the saved RL checkpoints (every 100 steps) of d20 and both d14 x700m2 seeds | 1: pick the step before the format breaks (validation selection) | 1 dump job, ~1 h | as run |
| 2 | d20 x700m2 + RL, seed 1 | is d20 > d14 | ~3 h | 95.6 |
| 3 | d14 s4000, x700m2 + `tinygsm_inv` ×5 (TinyGSM filtered to inverse phrasings, ~49K rows) + RL | 2 | filter + ~3 h | ~92.5 |
| 4 | d14 s3000, TinyGSM ×2 epochs + Magicoder ×2 + RL | H1 further: SFT instead of pretraining | ~4 h | ~80 |
| 5 | d20 pretraining planned for 4000 steps (full warmdown), then x700m2 + RL | the s4000 base is mid-warmdown | ~4 h + 3 h | ~95 |

## Jobs (submitted 2026-12-05, commit 3c478c2)

| Job | Name | Candidate | Setup |
|---|---|---|---|
| 5211523 | prep-r7 | 3 | builds `tinygsm_inv` (`my_filters:tinygsm_inverse`) |
| 5211524 | r7-curves | 1 | dump: d20 x700m2 RL steps 100–800; d14 x700m2 seeds 42 / 1, steps 200–1200 |
| 5211528 | d20-x700m2-r2 | 2 | d20 s4000, x700m2, `NANOCHAT_SEED=1`, RL 3e7/3e7 |
| 5211529 | x700m2-inv | 3 | d14 s4000, x700m2 + `tinygsm_inv:5`, RL 3e7/3e7 |
| 5211530 | s3000-x2 | 4 | d14 s3000, `tinygsm_xl:2` + Magicoder ×2, RL 3e7/3e7 |

5211525–27 failed at start (all variables passed as one string); resubmitted as 5211528–30, after prep-r7.
Candidate 5 (d20 planned for 4000 steps) not submitted.
