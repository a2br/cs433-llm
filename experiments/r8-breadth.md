# Round 8: breadth

**History.** Superseded: the current model and next steps are in `STATUS.md`. Kept from this round: two SFT stages (F) and MetaMath without its GSM8K copies (G).

Written 2026-12-07, before any result. Index: `STATUS.md`.

Rounds 2–7 mostly changed the SFT mixture on one base. Here: candidates that differ in kind, short pilots.

## Protocol

- Every arm gets the same short RL (1e7 math + 1e7 code, ~1% of B), since the score after SFT alone does not predict the score after RL.
- Reference arm: the `d14-333` step 3000 + `x1400m2` SFT checkpoint with the same short RL (its long RL gave 41.54, 1 seed).
- Score: official greedy on `data/val` (`results/*.json`). `scripts/probe.py` is a diagnostic only: accuracy with the answer format swapped
  (math ↔ python), and the mean accuracy of 8 samples at T = 1. The sampled score does not track the greedy one (Pearson 0.32 over 11
  models, 0.03 over the 9 after RL), so it selects nothing.
- One seed per arm. Full-pipeline noise is 0.5–5 points, so a difference under ~5 is a tie.
- Dropped: more than 5 below the reference. Kept for a second seed and full RL: 5 above it, or a tie that uses clearly less of B.

## A. Less pretraining, same SFT

Question: how much of the 60% of B spent on generic pretraining does the score need? If little, the rest can pay for a larger
model or more SFT.

| Arm | Job | Base | SFT | RL | % of B |
|---|---|---|---|---|---|
| a0-ref | 5228319 | step 3000 | `x1400m2` (existing) | 1e7/1e7 | ~76 |
| a2-s2000 | 5228318 | step 2000 | `x1400m2` | 1e7/1e7 | ~56 |
| a1-s1000 | 5228315 | step 1000 | `x1400m2` | 1e7/1e7 | ~36 |

Caveats:
- Steps 1000 and 2000 come from a run planned for 4666 steps, so their LR has not decayed as it would in a shorter run.
- SFT loads the pretraining optimizer state with its Muon weight decay: 0.167 / 0.115 / 0.053 at step 1000 / 2000 / 3000 (the code comment
  said 0). So the arms also differ in SFT weight decay. `chat_sft --weight-decay` now sets it; repeat the better arm with 0.053 if it is close.

## Why the score stalls near 40

`scripts/probe.py` on the best models (val suite, greedy; not the official evaluator, ±0.5 of it). The same problems asked in the
other answer format:

| Model | arithmetic | as Python | gsm8k_easy | as Python | python_math | as math |
|---|---|---|---|---|---|---|
| `d14-333-s3000-x1400m2` RL (41.54) | 43.5 | **92.5** | 32.0 | **64.6** | 76.0 | 27.5 |
| same, after SFT only | 8.0 | 85.5 | 17.0 | 64.0 | 73.0 | 13.5 |

With the Python accuracy in place of the native one on the two math subsets, all 11 models sit at 57–62, while their scores run from 27 to 41:
the recipes differ mostly in how much of a similar skill reaches the calculator format. 62 is an upper bound, not a forecast.
- arithmetic is mostly format and stopping. 200 bare questions ("What is 78 times 95?"); almost no SFT prompt looks like them. Wrong answers loop
  ("582 plus 74 is 582 plus 74 is…"), add a second step, or drop the minus sign. Stopping at the first correct calculator value would
  give 64.0 instead of 43.5 (best model).
- gsm8k_easy is mostly planning: the same oracle gives 37.4 instead of 32.0. Solving in prose is taught by 7.1K problems, in Python by 679K.

Averages of RL checkpoints from step 400 on, against the last checkpoint (probe, greedy): x1400m2 41.16 → 40.54, x700m2 39.01 → 40.95 and
35.64 → 38.04. Nearly all of it is arithmetic. +1.2 on average over 3 runs, within noise: not a candidate.

## Loader: long documents lose their tail

`nanochat/dataloader.py` packs whole documents into rows of 1025 tokens. A longer document never fits and only gives its first
tokens when nothing else fits; the rest is dropped but still counts in the mixture share. Simulated with realistic document lengths,
the `⅓ web / ⅓ math / ⅓ code` mixture trains on ~56 / 34 / 10. Splitting long documents into up to 8 rows (`--doc-windows 8`,
off by default) gives 33 / 33 / 34.

## B. Math-format data in two stages

- Question: is the calculator format starved? It is taught by 7.1K GSM8K problems, Python by 679K TinyGSM ones.
- Setup: `x1400m2` + `metamath_fwd:2` (148K forward MetaMath questions, answers without calculator calls), from step 3000. Then a short second
  SFT on calculator GSM8K and MBPP only (`gsm8k:2,gsm8k_short:4,mbpp:4`, LR 0.2, batch 128) to bring the calculator back.
- Weakness found after launch: 49% of the rows (72,130 of 148,095) repeat a GSM8K train question word for word, so only 57,285 questions are
  new, and stage 2 repeats problems that stage 1 already saw 6–18 times. A good result counts; a bad one does not settle the idea.
- Expected: gsm8k_easy and arithmetic up in math format, `python_math→math` up. Risk: MetaMath answers do not call the calculator.
- Drop if: arithmetic falls after stage 2, or the total is more than 5 below the reference.

## C. Same data, four times more updates

- Question: is 779 SFT steps of 524K tokens too few, too large updates? (Batch 512, LR 0.8 were never tuned at scale.)
- Setup: `x1400m2` with batch 128 (about 3100 steps) and LR 0.5 × pretraining. Same data, same FLOPs.
- Not a clean test: four times more steps at LR 0.5 also means ~2.5 times more cumulative weight decay (0.053, inherited).
- Drop if: score after RL is more than 5 below the reference. A tie is not worth keeping.

## D. Pretraining with the loader fix

- Question: does a base that really sees ⅓ code (and bodies, not headers) solve more?
- Setup: d8 proxy, same as `p1d-333` (`p1d-w8`, `--doc-windows 8`, then the `c1` SFT, 2 seeds). Reference: 14.71 ± 1.38 (3 seeds).
- Continue to d14 only if the d8 mean is at least 1 above the reference and neither seed is below it.

## E. RL that ends before its collapse

The best run's math reward on GSM8K train (T = 1, 50-step bins): 0.77 at step 100, 0.17 at step 300, back to 0.75 at step 850. Every d14
and d20 log shows the dip; both d20 runs end at 0.08–0.09. The learning rate decays to 0 over the token budget, so the budget is the
only control we have.

- Question: does RL with the LR at 0 before the dip keep the gain without the damage? And was d20 rejected because of it?
- Setup: RL 6e6/6e6 (~265 steps) on the existing SFT checkpoints `d14-333-s3000-x1400m2` and `d20-333-s4000-x700m2`.
- Expectation: little on d14, where the greedy score does not follow the dip (x700m2: 37.9 / 33.7 at step 200, 41.7 / 36.9 at step 400).
  On d20 it does (40.5 at step 100, 21.8 at step 300), so d20 is the real test, on both SFT seeds.
- Read: the reward curve first (no dip), then the score against the long RL of the same checkpoint (41.54; d20 39.51 and 32.5).
- The other arms use RL 1e7/1e7 (~440 steps), which may end inside the recovery. Check their reward curves before comparing scores.

## F. Python first, calculator last, GSM8K not memorised

SFT shows every GSM8K problem 6 times (18 if short), and 97% of the RL math problems are among them: RL starts at 0.74 reward on its
training problems, against 21% on held-out, easier ones (T = 1).

- Question: does RL gain more when the model has not memorised its problems, and when the calculator format comes last?
- Setup, from step 3000: stage 1 `tinygsm_xl:2,magicoder:1,smoltalk_py:1` (no GSM8K, no MBPP; `smoltalk_py` = 45.6K short Python functions,
  closer to mbpp than Magicoder). Stage 2 `gsm8k:3,gsm8k_short:2,mbpp:4,tinygsm_xl:0.05`, LR 0.3, batch 128. RL 1e7/1e7.
- Check first: mean math reward over the first 10 RL math steps below 0.5; otherwise it did not test the idea.
- Drop if: more than 2 below the reference after RL, or more than 40% of the arithmetic answers never call the calculator. Second seed if
  within −2 to +3.

## Jobs

Submitted 2026-12-07. A: commit d9acf3f. B, C, D: 60166c3.

| Job | Name | Arm | Setup |
|---|---|---|---|
| 5228294 | probe1 | – | `scripts.probe` on 6 existing models and 5 checkpoint averages |
| 5228312 | prep-r8 | – | builds `metamath_fwd`, `smoltalk_py` (first version of the filter, 3% `<<…>>` rows) |
| 5228557 | prep-r8b | – | rebuilds `metamath_fwd` without those rows |
| 5228330 | smoke-r8 | – | 4 steps each of prompt-loss SFT and stage 2: both run; not a result |
| 5228319 / 5228318 / 5228315 | a0-ref / a2-s2000 / a1-s1000 | A | see above |
| 5228558 | b-mm | B | `d14-333-s3000-x1400m2mm`, then `-st2`, RL 1e7/1e7 from `-st2` |
| 5228559 | c-b128 | C | `d14-333-s3000-x1400m2b128`, RL 1e7/1e7 |
| 5228560 / 5228561 | d-w8 / d-w8-s1 | D | `p1d-w8`, `p1d-w8-s1` (seeds 42, 1), SFT only |
| 5228640 | e-short-d14 | E | RL 6e6/6e6, tag `d14-333-s3000-x1400m2-r06` (commit 5e88715) |
| 5228641 | e-short-d20 | E | **failed** after 1 s: collided with 5228640 creating the same `.venv` (fixed in `runs/kuma.sbatch`) |
| 5228744 / 5228745 | e-short-d20 / e-short-d20-r2 | E | RL 6e6/6e6 on `d20-333-s4000-x700m2` and `d20-333-s4000-r2-x700m2`, tags `…-r06` (commit 97c2a39) |
| 5228743 | f-pyfirst | F | `d14-333-s3000-pyfirst`, then `-st2`, RL 1e7/1e7 from `-st2` (commit 97c2a39) |
| 5233861 | prep-r8c | – | builds `metamath_new` (2026-12-08, commit aefd55c, as the three below) |
| 5233863 | g-mmnew | G | `d14-333-s3000-pyfirstmm`, then `-st2`, RL 1e7/1e7 from `-st2` |
| 5233864 | f-pyfirst-r2 | F | **failed** after 2.5 min, before training: wandb login timed out |
| 5233887 | f-long | F | RL 3e7/3e7 from `d14-333-s3000-pyfirst-st2`, tag `…-st2-r3` |
| 5236082 | f-pyfirst-r2 | F | resubmitted with `WANDB_INIT_TIMEOUT=600` (commit 7669cf0): `d14-333-s3000-r2-pyfirst`, `-st2`, RL 1e7/1e7, `NANOCHAT_SEED=1` |
| 5236083 | g-mmnew-r2 | G | second seed of G (same commit and timeout): `d14-333-s3000-r2-pyfirstmm`, `-st2`, RL 1e7/1e7, `NANOCHAT_SEED=1` |
| 5236114 | g-long | G | RL 3e7/3e7 from `d14-333-s3000-pyfirstmm-st2`, tag `…-st2-r3` (commit e788ced): does the longer RL add to 45.14? |

## Results

Official scores, 1 seed per row. Subsets: mbpp_easy / python_math / arithmetic / gsm8k_easy.

| Arm | Model | Stage | Score | Subsets | % of B |
|---|---|---|---|---|---|
| – | `d14-333-s3000-x1400m2` (round 7) | RL 3e7/3e7 | 41.54 | 13.2 / 76.5 / 44.5 / 32.0 | 78.3 |
| A | a0-ref, same SFT | RL 1e7/1e7 | 33.97 | 5.5 / 72.0 / 30.5 / 27.9 | 76.3 |
| E | e-short-d14, same SFT | RL 6e6/6e6 | 34.30 | 9.9 / 75.5 / 20.5 / 31.3 | 75.9 |
| – | `d20-333-s4000-x700m2`, seeds 42 / 1 (round 7) | RL 3e7/3e7 | 39.51 / 32.47 | 11.0 / 76.5 / 51.5 / 19.0 and 5.5 / 73.5 / 32.5 / 18.4 | 95.7 |
| E | e-short-d20, e-short-d20-r2, same SFT | RL 6e6/6e6 | 40.89 / 32.27 | 11.0 / 76.0 / 55.5 / 21.1 and 12.1 / 66.0 / 34.0 / 17.0 | 93.1 |
| – | d8 `p1d-333` + `c1` (3 seeds, rounds 1–4) | SFT only | 14.71 ± 1.38 | 1.8 / 35.0 / 13.8 / 8.2 | 9.1 |
| D | d-w8, d-w8-s1 (`p1d-w8`, loader fix) + `c1` | SFT only | 13.57 / 16.50 | 2.2 / 37.5 / 10.5 / 4.1 and 3.3 / 32.5 / 20.0 / 10.2 | 9.1 |
| A | a2-s2000 | SFT only | 29.01 | 4.4 / 78.0 / 10.5 / 23.1 | 55.3 |
| A | a1-s1000 | SFT only | 24.41 | 2.2 / 66.0 / 7.0 / 22.4 | 35.4 |
| A | a2-s2000 | RL 1e7/1e7 | 31.19 | 6.6 / 71.0 / 22.0 / 25.2 | 56.4 |
| A | a1-s1000 | RL 1e7/1e7 | 29.84 | 3.3 / 70.0 / 27.0 / 19.0 | 36.5 |
| B | b-mm, stage 1 | SFT only | 32.03 | 7.7 / 77.0 / 6.0 / 37.4 | 77.2 |
| B | b-mm, stage 2 | SFT only | **38.08** | 9.9 / 74.0 / 31.0 / 37.4 | 77.4 |
| B | b-mm | RL 1e7/1e7 | 28.47 | 2.2 / 71.0 / 15.5 / 25.2 | 78.4 |
| C | c-b128 | SFT only | 29.58 | 5.5 / 78.0 / 11.0 / 23.8 | 75.3 |
| C | c-b128 | RL 1e7/1e7 | 29.22 | 0.0 / 77.0 / 21.5 / 18.4 | 76.3 |
| F | f-pyfirst, stage 1 | SFT only | 21.86 | 12.1 / 72.0 / 2.0 / 1.4 | 74.6 |
| F | f-pyfirst, stage 2 | SFT only | 33.92 | 15.4 / 66.5 / 30.0 / 23.8 | 75.1 |
| F | f-pyfirst | RL 1e7/1e7 | 40.89 | 14.3 / 70.5 / 47.5 / 31.3 | 76.1 |
| F | f-long, same SFT | RL 3e7/3e7 | 42.88 | 14.3 / 65.5 / 62.5 / 29.3 | 78.2 |
| G | g-mmnew, stage 1 | SFT only | 32.36 | 14.3 / 76.5 / 6.0 / 32.7 | 75.5 |
| G | g-mmnew, stage 2 | SFT only | 41.72 | 7.7 / 73.5 / 51.0 / 34.7 | 76.0 |
| G | g-mmnew | RL 1e7/1e7 | **45.14** | 5.5 / 75.5 / 63.5 / 36.1 | 77.1 |
| F | f-pyfirst-r2 (seed 1), stage 1 / stage 2 | SFT only | 24.22 / 33.22 | 14.3 / 76.5 / 2.0 / 4.1 and 6.6 / 69.5 / 35.0 / 21.8 | 74.6 / 75.1 |
| F | f-pyfirst-r2 (seed 1) | RL 1e7/1e7 | 41.82 | 8.8 / 72.5 / 44.5 / 41.5 | 76.1 |
| G | g-mmnew-r2 (seed 1), stage 1 / stage 2 | SFT only | 32.77 / 41.15 | 15.4 / 74.5 / 6.5 / 34.7 and 7.7 / 71.5 / 48.0 / 37.4 | 75.5 / 76.0 |
| G | g-mmnew-r2 (seed 1) | RL 1e7/1e7 | **47.67** | 12.1 / 80.0 / 60.5 / 38.1 | 77.1 |
| G | g-long, seed 42 SFT | RL 3e7/3e7 | 23.04 | 11.0 / 60.5 / 12.5 / 8.2 | 79.3 |
| F | mean of 2 seeds | RL 1e7/1e7 | 41.36 ± 0.66 | 11.5 / 71.5 / 46.0 / 36.4 | 76.1 |
| **G** | **mean of 2 seeds** | RL 1e7/1e7 | **46.41 ± 1.79** | 8.8 / 77.8 / 62.0 / 37.1 | 77.1 |

- E on d14: no reward dip (math 0.72–0.80, code 0.66–0.73 throughout), and still 7 below the long RL. On d14 the dip is not what costs points;
  a shorter RL costs arithmetic (44.5 → 30.5 → 20.5 for 3e7, 1e7, 6e6). **Dropped for d14.**
- E on d20: no dip in either seed (math 0.73–0.80, code 0.59–0.71), and the score ties the long RL: mean 36.58 against 35.99. The collapse was not
  what held d20 back, and d20 still does not beat d14 (37.22 ± 2.23). **Dropped.** It needs a fifth of the RL tokens, if d20 is ever used.
- D: mean 15.04 against 14.71 ± 1.38. Seed 42 is below the reference. The rule was +1 and no seed below: **dropped, no d14 pretraining.** The fix
  itself works: 97% of the tokens read are trained on, against 43%, and the three sources really get equal shares. With 2 seeds this rules
  out a large gain, not a small one. Per-source val bpb (measured on document beginnings): code 0.611 → 0.587, math 0.845 → 0.877, web 1.140 → 1.187.
- a0-ref: math reward stays at 0.62–0.80, but code reward falls from 0.73 to 0.38 at step 300 and ends at 0.45. mbpp 5.5 is partly that.
- F: +6.9 on the reference (33.97) with the same RL, and within 1 point of the best run ever (41.54) with a third of its RL. RL starts at 0.46 reward on its
  training problems (first 10 math steps; reference 0.73) and climbs: math 0.48 → 0.59, code 0.46 → 0.66, no dip. The lead
  is there before RL (33.92 against 27.84); RL adds about the same to both (+7.0, +6.1), so the question above is not answered by the score alone.
  **Kept**: second seed and full RL.
- B: the best score without RL so far (SFT-only runs were at most 31.6). MetaMath brings gsm8k_easy from 17 to 37, and the short calculator stage brings arithmetic
  from 6 to 31 without losing it. RL then destroys it: it starts at 0.90 on memorised problems and falls to 0.37 (math) and 0.46 (code).
  By the rule **dropped as is**; its SFT is the reason for G.
- f-long: +2.0 on the short RL and +1.3 on the best earlier run (41.54), both inside the noise. The gain is arithmetic (47.5 → 62.5); python_math loses 5. Its math reward
  falls to 0.01 around steps 650–850 and only recovers to 0.34: F does collapse, later than the others.
- G: the best score so far, and the best without RL (41.72 after stage 2). +11.2 on the reference, +4.3 on F (one seed each). Mechanism check passed: first 10 math
  steps 0.58, lowest math bin 0.62, no dip in code (0.46 → 0.63). mbpp drops in stage 2 and again in RL (14.3 → 7.7 → 5.5, of 91 problems).
  By the general rule (5 above the reference) **kept for a second seed**.
- Second seeds: F is 7.4 above the reference on average (the rule was 3), and G is 5.0 above F (the rule was 2), with both G seeds above both F seeds.
  **G replaces F.** Both G seeds pass the mechanism check (first 10 math steps 0.58, lowest math bin 0.62 and 0.63).
- g-long: **RL 3e7/3e7 dropped for G.** Math reward falls from 0.72 (step 350) to 0.02 (step 650) and never recovers; code 0.68 → 0.17 → 0.42. The score
  loses 22 points on the short RL. The 1e7 budget ends (LR at 0) at step ~420, just before this run starts to fall, so do not lengthen it.
- C: code reward collapses to 0.30, mbpp 0.0, 4.8 below the reference. A tie was not enough: **dropped**.
- A: 2.8 and 4.1 below the reference, inside the noise, for 20% and 40% less of B (and with another SFT weight decay). Not dropped, not followed
  up: F gains more. 1000–2000 steps of pretraining are worth a few points at most, so the budget is there for a larger model later.

RL math reward, first 10 math steps → lowest 50-step bin, all with RL 1e7/1e7:

| Arm | F | A s1000 | A s2000 | C | reference | B |
|---|---|---|---|---|---|---|
| start | 0.46 | 0.64 | 0.68 | 0.72 | 0.73 | 0.90 |
| lowest math bin | 0.48 | 0.49 | 0.65 | 0.20 | 0.64 | 0.37 |
| lowest code bin | 0.46 | 0.56 | 0.57 | 0.30 | 0.40 | 0.46 |

Memorisation fits F (no collapse within 1e7) and B (large collapse), but not C, which starts like the reference and collapses much further, nor `f-long`, which starts at
0.45 and collapses after step 500. It is at most part of the cause. One seed per arm, and F changes three things at once (order, repetition, `smoltalk_py`).

## G. F with new MetaMath questions

- Question: do B's gain on gsm8k_easy and F's RL add up, if RL does not train on questions the SFT has seen word for word?
- Setup: F, with `metamath_new:2` in stage 1. `metamath_new` is `metamath_fwd` without the questions that equal a GSM8K train question
  (`my_filters:metamath_forward_new`). Paraphrases of them stay, so RL may start above F's 0.46.
- Mechanism check: first 10 RL math steps below 0.7 and no math reward bin under 0.4.
- Decision: G replaces F if its score is at least 2 above the mean of F's two seeds; otherwise F stays.

## F, confirmed

- `f-pyfirst-r2`: the whole F pipeline with `NANOCHAT_SEED=1` (data order is fixed, so seeds differ by GPU nondeterminism only).
- `f-long`: RL 3e7/3e7 from the existing `d14-333-s3000-pyfirst-st2`, against the best run's 41.54. Keep F if the mean of the two seeds at RL 1e7/1e7 stays
  at least 3 above the reference.
