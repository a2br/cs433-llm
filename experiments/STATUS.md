# Status (branch `best-model`, not merged)

Updated 2026-12-07. Tag → config: `RUNS.md`. Scores ×100 on `data/val`; subsets: mbpp_easy / python_math / arithmetic / gsm8k_easy (%).

## Current best

Official evaluator scores (`results/*.json`).

- Best confirmed on 2 seeds: `d14-333` step 4000 + `x700m2` SFT + RL 3e7/3e7: **37.22 ± 2.23** (38.79, 35.64), 11.0 / 69.8 / 41.3 / 26.9, 91.7% of B.
- Best single run: `d14-333` **step 3000** + `x1400m2` SFT (TinyGSM 700K ×2 epochs, Magicoder ×2) + same RL: **41.54** (1 seed),
  13.2 / 76.5 / 44.5 / 32.0, **78.3% of B**. Not replicated.

## Research tree

Model lineage with scores: `TREE.md`.

## What we know

| Finding | Evidence |
|---|---|
| Math + code pretraining data ≫ web only | P1: 5.35 → 9.39 (d8) |
| Scale is the largest single gain | d8 → d14, same SFT: 9.39 → 13.93; best post-training ~17 → 28.5 |
| d14 is compute-optimal for B | 164M scaling params, 14.9 tok/param (Chinchilla ≈ 20) |
| SmolTalk stops the model from calling the calculator | no-call on arithmetic 78–90% with it, 1–30% without |
| RL is worth ~5–6 points after the small SFT, ~4–14 after the large one; needs code RL | 22.16 → 28.10, 24.01 → 28.84; x700m2 +7–8, x1400m2 +13.7; cutting code RL: mbpp 2.2% (B), 0.4% (d8) |
| Noise | full pipeline, sd over 2 seeds: 0.5 (ncsh), 1.2 (x700), 2.2 (x700m2), 5.0 (d20); SFT alone ±2, mbpp ±4 per seed |

## How the best model fails

| Subset | Failure (share of the subset) | Tool |
|---|---|---|
| mbpp_easy | wrong algorithm: ~50% fail the test shown in the prompt, ~30% crash on it (TypeError); syntax ≤ 9% | `tools/code_diagnosis.py` |
| python_math | wrong operation (~40% of the subset); `//` for `/` (3–6%) | `tools/code_diagnosis.py` |
| arithmetic | stopping after the right value (42–60%); invented numbers (2–16%) | `tools/math_diagnosis.py` |
| gsm8k_easy | wrong plan (~58%), unchanged by SFT mix, RL or d8 → d14 | `tools/math_diagnosis.py` |

## Open hypotheses (round 5: `r5-capacity.md`)

| # | Hypothesis | Test | Status |
|---|---|---|---|
| H1 | The logic failures (wrong operation, wrong algorithm) come from too little problem-solving data: 93% of compute is generic pretraining, ~2.5% SFT | Large SFT (all 700K TinyGSM, Magicoder ×2) on the step-4000 base, same RL | **supported**: 24.9 → 28.5 → 35.6 (2 seeds) → 37.2 (Magicoder ×2, 2 seeds) |
| H2 | A deeper, thinner model reasons better (MobileLLM) | d8 FLOPs: d12×448 +2.27 (3/3 seeds), d16×384 noise. d20×768 at d14 FLOPs | supported at d8; not at scale: d20 35.99 ± 4.98 vs d14 37.22 ± 2.23 (2 seeds each) |
| H3 | Stopping on arithmetic is fixed by more RL, not by SFT data | D 5e7 (step 2100): stopping 42 → 17%, but 26% of arithmetic answers skip the calculator and are gibberish (drift: no arithmetic prompts in RL). D-r3 (3e7), D-curve, D-f9 (9e7) | partly supported |
| H4 | The best RL step is before the end (drift on arithmetic) | D-curve: flat after step 600 within ±3 noise | not supported |

## Jobs

None running. Round 7 done: `r7-plan.md`. Rounds 5–6: `r5-capacity.md`.

## Rules to remember

Catalog data only; pretraining datasets only in pretraining, post-training datasets only in SFT; no generated data;
RL problems fixed. Nothing merged to main; shared runs in `/work/cs-433/ghost-summoners` (`tools/kuma-share`).
