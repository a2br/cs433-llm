# Status (branch `best-model`, not merged)

Updated 2026-12-07. Tag → config: `RUNS.md`. Scores ×100 on `data/val`; subsets: mbpp_easy / python_math / arithmetic / gsm8k_easy (%).

## Current best

Official evaluator scores (`results/*.json`).

- Best confirmed on 2 seeds: `d14-333` step 4000 + `x700m2` SFT + RL 3e7/3e7: **37.22 ± 2.23** (38.79, 35.64), 11.0 / 69.8 / 41.3 / 26.9, 91.7% of B.
- Best single run: `d14-333` **step 3000** + `x1400m2` SFT (TinyGSM 700K ×2 epochs, Magicoder ×2) + same RL: **41.54** (1 seed),
  13.2 / 76.5 / 44.5 / 32.0, **78.3% of B**. Not replicated.

## Research tree

```
V0 baseline (d12, web only, V0 SFT, 35% of B)                         8.00   1.1 / 26.5 / 1.0 / 3.4
└─ P1 pretraining mix, d8 (pt-p1-mix.md)
   ├─ web only 5.35 ✗ · 50/30/20 7.67 · 35/35/30 9.47
   └─ ⅓ web/math/code ✓                                               9.39 ± 0.91
      ├─ P2 code filter ✗                                              8.16 / 4.73
      ├─ d8 post-training, 3 bases (best-model.md)
      │  ├─ codegsm SFT 11.51 → RL 1e7 13.35 ✗ → RL 3e7 17.47
      │  ├─ cgnm SFT 12.12 → RL 1e7 ✓                                  16.87 ± 1.16   3.7 / 37.0 / 17.5 / 9.3
      │  │  └─ math-only RL 15.50 ✗ · cgst 16.53 ✗ · cgsh 17.12 (d8 saturates)
      │  ├─ C: no SmolTalk, SFT only: c1 14.71 · c2 14.77 · c3 15.57 · c4 13.92 (stopping unchanged)
      │  └─ R5 shape test at d8 FLOPs: d12×448 ✓ 16.98 ± 1.43 (+2.27 paired) · d16×384 15.39
      │     └─ d20×768 at d14 FLOPs: ncsh readout 26.26 (d14: 22.16 / 24.01)
      │        └─ step 4000 + x700m2 + RL                               35.99 ± 4.98 (39.51, 32.47)   8.2 / 75.0 / 42.0 / 18.7
      └─ d14, 92.9% of B
         ├─ V0 SFT readout                                             13.93
         ├─ cgnm SFT 21.79 → RL 3e7                                    25.15
         ├─ nc SFT 18.35 → RL ✗                                        24.41
         ├─ ncsh SFT 22.16 / 24.01 → RL 3e7/3e7 ★                     28.47 ± 0.52   8.8 / 54.5 / 29.5 / 21.1
         │  └─ B: RL 4e7 math / 2e7 code ✗                             25.41   2.2 / 48.5 / 28.5 / 22.4
         └─ base step 4000 (79.7% of B)
            ├─ D: ncsh SFT 24.32 → RL 5e7/5e7 (step 2100, 87% of B)   28.19   9.9 / 52.0 / 32.5 / 18.4
            ├─ D curve (steps 300–2100): flat after 600 (24.5–28.2)
            └─ R5 large SFT → RL 3e7: 100K 24.90 · 350K 28.45 · 700K 36.43 / 34.70 · Magicoder ×3 37.38
               └─ 700K + Magicoder ×2 ★                                    37.22 ± 2.23   11.0 / 69.8 / 41.3 / 26.9
                  ├─ + inverse TinyGSM ×5 ✗                                29.16   3.3 / 61.5 / 26.0 / 25.9
                  └─ base step 3000, TinyGSM ×2 epochs (78.3% of B)        41.54 (1 seed)   13.2 / 76.5 / 44.5 / 32.0
```

## What we know

| Finding | Evidence |
|---|---|
| Math + code pretraining data ≫ web only | P1: 5.35 → 9.39 (d8) |
| Scale is the largest single gain | d8 → d14, same SFT: 9.39 → 13.93; best post-training ~17 → 28.5 |
| d14 is compute-optimal for B | 164M scaling params, 14.9 tok/param (Chinchilla ≈ 20) |
| SmolTalk stops the model from calling the calculator | no-call on arithmetic 78–90% with it, 1–30% without |
| RL is worth ~6 points and needs code RL | 22.16 → 28.10, 24.01 → 28.84; cutting code RL: mbpp 2.2% (B), 0.4% (d8) |
| Noise | full pipeline ±0.5 (2 seeds), SFT alone ±2, mbpp ±4 per seed |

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
