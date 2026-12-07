# Round 8: breadth

Written 2026-12-07, before any result. Index: `STATUS.md`.

Rounds 2–7 mostly changed the SFT mixture on one base. Here: candidates that differ in kind, short pilots.

## Protocol

- Every arm gets the same short RL (1e7 math + 1e7 code, ~1% of B), since the score after SFT alone does not predict the score after RL.
- Reference arm: the `d14-333` step 3000 + `x1400m2` SFT checkpoint with the same short RL (its long RL gave 41.54, 1 seed).
- Score: greedy on `data/val`. Also `scripts/probe.py`: mean accuracy of 8 samples at T = 1 (less noisy), and accuracy with the
  answer format swapped (math ↔ python), which separates skill from format.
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

Caveat: steps 1000 and 2000 come from a run planned for 4666 steps, so their LR has not decayed as it would in a shorter run.

## Why the score stalls near 40

`scripts/probe.py` on the best models (val suite, greedy; not the official evaluator, ±0.5 of it). The same problems asked in the
other answer format:

| Model | arithmetic | as Python | gsm8k_easy | as Python | python_math | as math |
|---|---|---|---|---|---|---|
| `d14-333-s3000-x1400m2` RL (41.54) | 43.5 | **92.5** | 32.0 | **64.6** | 76.0 | 27.5 |
| same, after SFT only | 8.0 | 85.5 | 17.0 | 64.0 | 73.0 | 13.5 |

The model solves the arithmetic questions in Python and fails them in the calculator format. The gap (49 points on arithmetic, 33 on
gsm8k_easy) is format, not skill, and it is the largest gap we know of. Arithmetic is 200 bare questions ("What is 78 times 95?");
no SFT source contains such prompts. Wrong answers loop ("582 plus 74 is 582 plus 74 is…"), add a second step, or drop the minus sign.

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
- Expected: gsm8k_easy and arithmetic up in math format, `python_math→math` up. Risk: MetaMath answers do not call the calculator.
- Drop if: arithmetic falls after stage 2, or the total is more than 5 below the reference.

## C. Same data, four times more updates

- Question: is 779 SFT steps of 524K tokens too few, too large updates? (Batch 512, LR 0.8 were never tuned at scale.)
- Setup: `x1400m2` with batch 128 (about 3100 steps) and LR 0.5 × pretraining. Same data, same FLOPs.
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
- Read: the reward curve first (no dip), then the score against the long RL of the same checkpoint (41.54; d20 39.51 and 32.5).
- The other arms use RL 1e7/1e7 (~440 steps), which may end inside the recovery. Check their reward curves before comparing scores.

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
| 5228640 / 5228641 | e-short-d14 / e-short-d20 | E | RL 6e6/6e6, tags `…-x1400m2-r06`, `d20-333-s4000-x700m2-r06` (commit 5e88715) |
